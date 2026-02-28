import torch
from .rigid_utils import Rigid
from .residue_constants import restype_order
import numpy as np
import pandas as pd
from .geometry import atom37_to_torsions, atom14_to_atom37, atom14_to_frames
import os
       
class MDGenDataset(torch.utils.data.Dataset):
    def __init__(self, args, split, repeat=1):
        super().__init__()
        self.df = pd.read_csv(split, index_col='name')
        self.args = args
        self.repeat = repeat
        self.csv_dir = os.path.dirname(split)
    def __len__(self):
        if self.args.overfit_peptide:
            return 1000
        return self.repeat * len(self.df)

    def __getitem__(self, idx):
        idx = idx % len(self.df)
        # @@@@@@@@@@@datapreprocess for a b c
        Letter = ['A', 'B', 'C']
        torsions_list = []
        torsion_mask_list = []
        trans_list = []
        rots_list = []
        seqres_list = []
        mask_list = []
        chain_id_list = []
        start = 0 

        for letter in Letter : 
            # @@@@@@@@@@@datapreprocess 這邊用不到
            # if self.args.overfit:
            #     idx = 0
            # if self.args.overfit_peptide is None:
            # @@@@@@@@@@@datapreprocess 這邊用不到
            name = self.df.index[idx]
            window_csv = f'{self.csv_dir}/{name}.csv'
            self.df_window = pd.read_csv(window_csv, index_col='name')
            seqres = self.df_window.seqres[f'{name}_{letter}']
            
            # @@@@@@@@@@@datapreprocess 這邊用不到
            # else:
            #     name = self.args.overfit_peptide
            #     seqres = name
            # if self.args.atlas:
            #     i = np.random.randint(1, 4)
            #     full_name = f"{name}_R{i}"
            # else:
            #     full_name = name
            # @@@@@@@@@@@datapreprocess 這邊用不到
            full_name = name
        
            arr = np.lib.format.open_memmap(f'{self.args.data_dir}/{name}_{letter}.npy', 'r')

            # @@@@@@@@@@@datapreprocess 這邊用不到
            # 這邊因為data preprocess的時候已經做過frame interval了
            # if self.args.frame_interval:
            #     arr = arr[::self.args.frame_interval]
            # @@@@@@@@@@@datapreprocess 這邊用不到

            # @@@@@@@@@@@datapreprocess 這邊用不到
            # frame_start = np.random.choice(np.arange(arr.shape[0] - self.args.num_frames))
            # if self.args.overfit_frame:
            #     frame_start = 0
            # @@@@@@@@@@@datapreprocess 這邊用不到

            frame_start = 0
            end = frame_start + self.args.num_frames
            arr = np.copy(arr[frame_start:end]).astype(np.float32) # / 10.0 # convert to nm
            if self.args.copy_frames:
                arr[1:] = arr[0]

            # arr should be in ANGSTROMS
            frames = atom14_to_frames(torch.from_numpy(arr))
            seqres = np.array([restype_order[c] for c in seqres])
            aatype = torch.from_numpy(seqres)[None].expand(self.args.num_frames, -1)
            atom37 = torch.from_numpy(atom14_to_atom37(arr, aatype)).float()
            
            L = frames.shape[1]
            mask = np.ones(L, dtype=np.float32)

            # @@@@@@@@@@@datapreprocess 這邊用不到
            # if self.args.no_frames:
            #     return {
            #         'name': full_name,
            #         'frame_start': frame_start,
            #         'atom37': atom37,
            #         'seqres': seqres,
            #         'mask': restype_atom37_mask[seqres], # (L,)
            #     }
            # @@@@@@@@@@@datapreprocess 這邊用不到

            torsions, torsion_mask = atom37_to_torsions(atom37, aatype)
            torsion_mask = torsion_mask[0]

            # @@@@@@@@@@@datapreprocess chainID
            if letter == 'A':
                cid = 0
                start = np.random.randint(0, L - self.args.crop + 1)
            elif letter == 'B':
                cid = 1
            elif letter == 'C':
                cid = 2
            chain_id = np.full(len(seqres), cid, dtype=np.int64)
            # @@@@@@@@@@@datapreprocess chainID

            if self.args.atlas:
                if L > self.args.crop:
                    torsions = torsions[:,start:start+self.args.crop]
                    frames = frames[:,start:start+self.args.crop]
                    seqres = seqres[start:start+self.args.crop]
                    mask = mask[start:start+self.args.crop]
                    torsion_mask = torsion_mask[start:start+self.args.crop]
                    chain_id = chain_id[start:start+self.args.crop] # @@@@@@@@@@@ chainID
                
                elif L < self.args.crop:
                    pad = self.args.crop - L
                    frames = Rigid.cat([
                        frames, 
                        Rigid.identity((self.args.num_frames, pad), requires_grad=False, fmt='rot_mat')
                    ], 1)
                    mask = np.concatenate([mask, np.zeros(pad, dtype=np.float32)])
                    seqres = np.concatenate([seqres, np.zeros(pad, dtype=int)])
                    torsions = torch.cat([torsions, torch.zeros((torsions.shape[0], pad, 7, 2), dtype=torch.float32)], 1)
                    torsion_mask = torch.cat([torsion_mask, torch.zeros((pad, 7), dtype=torch.float32)])
                    # @@@@@@@@@@@datapreprocess chainID
                    chain_id = np.concatenate(
                    [chain_id, np.full(pad, 3, dtype=np.int64)]    # ✅ padding = 3
                    )# @@@@@@@@@@@datapreprocess chainID

            # @@@@@@@@@@@datapreprocess concate1
            #只有torsions,torsion_mask,frames._trans,frames._rots._rot_mats,seqres,mask會concate
            torsions_list.append(torsions)                     # (T, L, 7, 2)
            torsion_mask_list.append(torsion_mask)             # (L, 7)
            trans_list.append(frames._trans)                   # (T, L, 3)
            rots_list.append(frames._rots._rot_mats)           # (T, L, 3, 3)
            seqres_list.append(seqres)                         # (L,)
            mask_list.append(mask)                             # (L,)
            chain_id_list.append(chain_id)                     # (L,)
            # @@@@@@@@@@@datapreprocess concate1
        # @@@@@@@@@@@datapreprocess for a b c
        # @@@@@@@@@@@datapreprocess concate2
        torsions = torch.cat(torsions_list, dim=1)          # (T, L_total, 7, 2)
        torsion_mask = torch.cat(torsion_mask_list, dim=0)  # (L_total, 7)
        trans = torch.cat(trans_list, dim=1)                # (T, L_total, 3)
        rots = torch.cat(rots_list, dim=1)                  # (T, L_total, 3, 3)
        seqres = np.concatenate(seqres_list, axis=0)        # (L_total,)
        mask = np.concatenate(mask_list, axis=0)            # (L_total,)
        chain_ids = np.concatenate(chain_id_list, axis=0)   # (L_total,)
        # @@@@@@@@@@@datapreprocess concate2
        return {
            'name': full_name,
            'frame_start': frame_start,
            'torsions': torsions,
            'torsion_mask': torsion_mask,
            'trans': trans, #frames._trans
            'rots': rots, #frames._rots._rot_mats
            'seqres': seqres,
            'mask': mask, # (L,)
            'chain_ids': chain_ids, #new
        }

