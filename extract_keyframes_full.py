from pathlib import Path
import argparse, csv, re, sys, time
import cv2

POSITIONS=[0.05,0.18,0.31,0.44,0.56,0.69,0.82,0.95]

def vid(p):
 m=re.match(r'^(\d+)_',p.stem); return int(m.group(1)) if m else None

def resize(frame,max_side):
 h,w=frame.shape[:2]; scale=min(1.0,max_side/max(h,w))
 return cv2.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else frame

def ids_from_parquet(meta):
 import pandas as pd
 ids=set()
 for p in sorted(meta.glob('*.parquet')):
  ids.update(pd.read_parquet(p,columns=['video_id']).video_id.astype(int).tolist())
 return ids

def extract(path,out,quality,max_side,overwrite=False):
 v=vid(path); folder=out/str(v); folder.mkdir(parents=True,exist_ok=True)
 cap=cv2.VideoCapture(str(path)); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0); fps=float(cap.get(cv2.CAP_PROP_FPS) or 0)
 w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
 dur=total/fps if total>0 and fps>0 else 0; rows=[]
 if not cap.isOpened() or total<=0:
  cap.release(); return [{'video_id':v,'video_file':path.name,'position':p,'status':'open_failed'} for p in POSITIONS]
 for i,p in enumerate(POSITIONS,1):
  target=folder/f'frame_{i:02d}_p{int(p*100):02d}.jpg'; idx=max(0,min(total-1,round((total-1)*p)))
  if target.exists() and target.stat().st_size>0 and not overwrite:
   status='skipped_existing'
  else:
   cap.set(cv2.CAP_PROP_POS_FRAMES,idx); ok,frame=cap.read(); status='ok' if ok and frame is not None else 'read_failed'
   if status=='ok':
    frame=resize(frame,max_side)
    if not cv2.imwrite(str(target),frame,[cv2.IMWRITE_JPEG_QUALITY,quality]): status='write_failed'
  rows.append({'video_id':v,'video_file':path.name,'position':p,'frame_index':idx,'fps':round(fps,4),'duration_sec':round(dur,3),'source_width':w,'source_height':h,'output_file':str(target),'status':status})
 cap.release(); return rows

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--video-dir',default='data/videos'); ap.add_argument('--metadata-dir',default='data/metadata'); ap.add_argument('--output-dir',default='data/keyframes_8'); ap.add_argument('--quality',type=int,default=85); ap.add_argument('--max-side',type=int,default=384); ap.add_argument('--overwrite',action='store_true'); a=ap.parse_args()
 source=Path(a.video_dir); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
 try: labelled=ids_from_parquet(Path(a.metadata_dir))
 except Exception as e: print('Metadata read failed:',e,file=sys.stderr); sys.exit(2)
 candidates={vid(p):p for p in source.glob('*.mp4') if p.stat().st_size>0 and vid(p) is not None}
 files=[candidates[i] for i in sorted(labelled) if i in candidates]; missing=sorted(labelled-set(candidates))
 print(f'Labelled IDs: {len(labelled)} | matched videos: {len(files)} | missing: {len(missing)}')
 if missing: (out/'missing_video_ids.txt').write_text('\n'.join(map(str,missing)),encoding='utf-8')
 manifest=out/'keyframe_manifest.csv'; failures=out/'keyframe_failures.csv'; rows=[]; start=time.time()
 for n,p in enumerate(files,1):
  print(f'[{n}/{len(files)}] {p.name}',flush=True); rows.extend(extract(p,out,a.quality,a.max_side,a.overwrite))
  if n%50==0:
   with manifest.open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
 with manifest.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
 bad=[r for r in rows if r['status'] not in ('ok','skipped_existing')]
 with failures.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(bad)
 print(f'Finished in {(time.time()-start)/60:.1f} min | frames {len(rows)} | failures {len(bad)} | manifest {manifest}')
if __name__=='__main__': main()
