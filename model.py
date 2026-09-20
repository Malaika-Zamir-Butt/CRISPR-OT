import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import SAGEConv, GATv2Conv, global_mean_pool, BatchNorm
from torch_geometric.data import Data
from torch.utils.data import Dataset as TorchDataset


class ModalityEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, out_dim=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim,hidden_dim), nn.LayerNorm(hidden_dim),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim,out_dim), nn.LayerNorm(out_dim), nn.ReLU())
    def forward(self, x): return self.net(x)


class HiCGraphEncoder(nn.Module):
    def __init__(self, in_dim=4, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim,32), nn.ReLU(),
            nn.Linear(32,64),    nn.ReLU(),
            nn.Linear(64,out_dim), nn.ReLU())
    def forward(self, ea, bs):
        return self.net(ea.mean(dim=0,keepdim=True).expand(bs,-1))


class CrossModalFusion(nn.Module):
    def __init__(self, gnn_dim=256, seq_dim=128, out_dim=256, n_heads=4):
        super().__init__()
        self.seq_proj=nn.Linear(seq_dim*2,gnn_dim)
        self.attn=nn.MultiheadAttention(gnn_dim,n_heads,dropout=0.1,batch_first=True)
        self.norm1=nn.LayerNorm(gnn_dim); self.norm2=nn.LayerNorm(gnn_dim)
        self.ffn=nn.Sequential(nn.Linear(gnn_dim,gnn_dim*2),nn.ReLU(),
                                nn.Dropout(0.1),nn.Linear(gnn_dim*2,out_dim))
    def forward(self,gf,ge,te):
        sp=self.seq_proj(torch.cat([ge,te],dim=-1)).unsqueeze(1)
        gf=gf.unsqueeze(1); ao,_=self.attn(gf,sp,sp)
        x=self.norm1(gf+ao); return self.norm2(x+self.ffn(x)).squeeze(1)


class GraphCRISPR3D_V42(nn.Module):
    """
    V4.2 changes vs V4:
      enc_epi    : 5→7 dim (ATAC + H3K9me3 + H3K27me3)
      cell_emb   : Embedding(4→5, 128) — adds CD34+ cell type
      classifier : input 608 unchanged
    """
    def __init__(self, dropout=0.4, guide_mask_p=0.5):
        super().__init__()
        self.guide_mask_p=guide_mask_p
        self.enc_guide=ModalityEncoder(768,256,128)
        self.enc_target=ModalityEncoder(768,256,128)
        self.enc_epi=ModalityEncoder(7,32,128)
        self.enc_therm=ModalityEncoder(10,32,128)
        self.enc_mm=ModalityEncoder(16,32,128)
        self.enc_context=ModalityEncoder(4,16,64)
        self.enc_mask=ModalityEncoder(4,16,32)
        self.hic_graph_enc=HiCGraphEncoder(4,128)
        self.sage1=SAGEConv(384,256); self.sage1_bn=BatchNorm(256)
        self.sage2=SAGEConv(256,256); self.sage2_bn=BatchNorm(256)
        self.gat1=GATv2Conv(256,64,heads=4,dropout=dropout,edge_dim=4)
        self.gat1_bn=BatchNorm(256)
        self.gat2=GATv2Conv(256,64,heads=4,dropout=dropout,edge_dim=4)
        self.gat2_bn=BatchNorm(256)
        self.pool_proj=nn.Linear(256,256)
        self.cross_modal=CrossModalFusion(256,128,256,4)
        self.cell_emb=nn.Embedding(5,128)
        self.classifier=nn.Sequential(
            nn.Linear(608,256),nn.ReLU(),nn.Dropout(dropout),
            nn.Linear(256,128),nn.ReLU(),nn.Dropout(dropout),
            nn.Linear(128,1))

    def forward(self,data):
        ge=data.guide_emb; te=data.target_emb
        ei=data.edge_index; ea=data.edge_attr
        batch=data.batch; cid=data.cell_id.squeeze()
        ctx=data.context_feat; feat_mask=data.feat_mask
        bs=ge.shape[0]
        if self.training and self.guide_mask_p>0:
            m=(torch.rand(bs,device=ge.device)>self.guide_mask_p).float().unsqueeze(1)
            ge=ge*m; te=te*m
        ge=self.enc_guide(ge); te=self.enc_target(te)
        x=torch.cat([self.enc_epi(data.x_epi),
                     self.enc_therm(data.x_therm),
                     self.enc_mm(data.x_mm)],dim=-1)
        x=F.relu(self.sage1_bn(self.sage1(x,ei)))
        x=F.dropout(x,0.3,self.training)
        x=F.relu(self.sage2_bn(self.sage2(x,ei)))
        x=F.dropout(x,0.3,self.training)
        x=F.relu(self.gat1_bn(self.gat1(x,ei,ea)))
        x=F.dropout(x,0.3,self.training)
        x=F.relu(self.gat2_bn(self.gat2(x,ei,ea)))
        x=global_mean_pool(x,batch); x=self.pool_proj(x)
        x=self.cross_modal(x,ge,te)
        hg=self.hic_graph_enc(ea,bs)
        ce=self.cell_emb(cid)
        if ce.dim()==1: ce=ce.unsqueeze(0)
        ctx_e=self.enc_context(ctx); mk=self.enc_mask(feat_mask)
        return self.classifier(torch.cat([x,hg,ctx_e,mk,ce],dim=-1))


def build_graph_v42(epi,therm,mm,hic,label,cell,ge,te,ctx,mask):
    N=46; src=[]; dst=[]
    for i in range(20): src.extend([i,i+20]); dst.extend([i+20,i])
    for p in range(3):
        pn=43+p; dn=40+p; src.extend([pn,dn]); dst.extend([dn,pn])
    for i in range(19): src.extend([i,i+1]); dst.extend([i+1,i])
    for i in range(22): j=i+20; src.extend([j,j+1]); dst.extend([j+1,j])
    ei=torch.tensor([src,dst],dtype=torch.long); ne=len(src)
    ea=torch.tensor(np.tile(np.nan_to_num(hic),(ne,1)),dtype=torch.float32)
    sw=torch.ones(N,1,dtype=torch.float32); sw[11:22]=1.5; sw[43:46]=2.0
    return Data(
        x_epi=torch.tensor(np.tile(epi,(N,1)),dtype=torch.float32)*sw,
        x_therm=torch.tensor(np.tile(therm,(N,1)),dtype=torch.float32)*sw,
        x_mm=torch.tensor(np.tile(mm,(N,1)),dtype=torch.float32)*sw,
        edge_index=ei, edge_attr=ea,
        y=torch.tensor([label],dtype=torch.float32),
        cell_id=torch.tensor([cell],dtype=torch.long),
        guide_emb=torch.tensor(ge,dtype=torch.float32).unsqueeze(0),
        target_emb=torch.tensor(te,dtype=torch.float32).unsqueeze(0),
        context_feat=torch.tensor(ctx,dtype=torch.float32).unsqueeze(0),
        feat_mask=torch.tensor(mask,dtype=torch.float32).unsqueeze(0))


class CRISPRDataset_V42(TorchDataset):
    def __init__(self,idx,epi,therm,mm,hic,labels,cells,ge,te,ctx,masks):
        self.idx=idx; self.epi=epi; self.therm=therm; self.mm=mm
        self.hic=hic; self.labels=labels; self.cells=cells
        self.ge=ge; self.te=te; self.ctx=ctx; self.masks=masks
    def __len__(self): return len(self.idx)
    def __getitem__(self,i):
        j=self.idx[i]
        return build_graph_v42(
            self.epi[j],self.therm[j],self.mm[j],self.hic[j],
            self.labels[j],self.cells[j],self.ge[j],self.te[j],
            self.ctx[j],self.masks[j])