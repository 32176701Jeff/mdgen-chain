import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--split', type=str)
parser.add_argument('--sim_dir', type=str, default='/data/cb/scratch/datasets/atlas')
parser.add_argument('--outdir', type=str, default='./data_atlas')
parser.add_argument('--num_workers', type=int, default=1)
parser.add_argument('--suffix', type=str, default='')
parser.add_argument('--atlas', action='store_true')
parser.add_argument('--stride', type=int, default=1)
args = parser.parse_args()

import mdtraj, os, tqdm
import pandas as pd 
from multiprocessing import Pool
import numpy as np
from mdgen import residue_constants as rc

os.makedirs(args.outdir, exist_ok=True)

name = os.path.join(args.split,'name.csv')
df = pd.read_csv(name)
proteins = df.proteins
fragments = df.fragments

def main():
    jobs = [[p, f] for p, f in zip(proteins, fragments)]
    if args.num_workers > 1:
        p = Pool(args.num_workers)
        p.__enter__()
        __map__ = p.imap
    else:
        __map__ = map
    for _ in tqdm.tqdm(__map__(do_job, jobs), total=len(jobs)):
        pass
    if args.num_workers > 1:
        p.__exit__(None, None, None)

def traj_to_atom14(traj):
    arr = np.zeros((traj.n_frames, traj.n_residues, 14, 3), dtype=np.float16)
    for i, resi in enumerate(traj.top.residues):
        for at in resi.atoms:
            if at.name not in rc.restype_name_to_atom14_names[resi.name]:
                print(resi.name, at.name, 'not found'); continue
            j = rc.restype_name_to_atom14_names[resi.name].index(at.name)
            arr[:,i,j] = traj.xyz[:,at.index] * 10.0
    return arr

def export_sequence_to_csv(pdb_path, protein_id, fragment_id, out_csv):
    """
    讀取 PDB 轉換為 1 字母序列，並切分為 A, B, C 三鏈輸出 CSV。
    
    Args:
        pdb_path (str): 輸入的 PDB 檔案路徑
        protein_id (str): 蛋白質名稱 (如 'aaa')
        fragment_id (str): 片段編號 (如 '1')
        out_csv (str): 輸出的 CSV 檔名
    """
    #
    top = mdtraj.load_topology(pdb_path)
    full_sequence = ""
    for res in top.residues:
        one_letter = rc.restype_3to1.get(res.name, 'X')
        full_sequence += one_letter
    #
    chain_len = 85
    chains = ['A', 'B', 'C']
    rows = []
    for i, chain_name in enumerate(chains):
        start = i * chain_len
        end = (i + 1) * chain_len
        sub_seq = full_sequence[start:end]
        if len(sub_seq) < chain_len and len(sub_seq) > 0:
            print(f"⚠️ 警告: {chain_name} 鏈長度不足 {chain_len} (實際長度: {len(sub_seq)})")
        rows.append({
            "protein": protein_id,
            "fragment": fragment_id,
            "chain": chain_name,
            "seqres": sub_seq
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"✅ 成功產出 CSV: {out_csv}")

def do_job(job):
    try:
        protein_id,fragment_id=job[0],job[1]
        pdb_path = f'{args.sim_dir}/{protein_id}/{fragment_id}.pdb'
        reseq_csv = f'{args.split}/{protein_id}-{fragment_id}.csv'
        traj = mdtraj.load(f'{args.sim_dir}/{protein_id}/{fragment_id}.xtc', top=pdb_path) 
        traj.atom_slice([a.index for a in traj.top.atoms if a.element.symbol != 'H'], True)
        traj.superpose(traj)
        arr = traj_to_atom14(traj)
        full_arr = arr[::args.stride]
        #
        chain_len = 85
        np.save(f'{args.outdir}/{protein_id}-{fragment_id}-A.npy', full_arr[:, 0:chain_len])
        np.save(f'{args.outdir}/{protein_id}-{fragment_id}-B.npy', full_arr[:, chain_len:2*chain_len])
        np.save(f'{args.outdir}/{protein_id}-{fragment_id}-C.npy', full_arr[:, 2*chain_len:3*chain_len])
        #
        export_sequence_to_csv(pdb_path, protein_id, fragment_id, reseq_csv)
    except Exception as e:
        print(f"❌ Error processing {protein_id}: {e}")
        return


if __name__ == "__main__":
    main()