"""Save actual HILTBIN1 Hilti image/gravity inputs plus deterministic stress cases.
Requires numpy and opencv-python. Never changes the input dataset.
Gravity is negative normalized recorded acceleration rotated by T_SC; it is a
controlled benchmark input, not a ground-truth gravity or estimator replay.
"""
from pathlib import Path
import argparse, json, struct
def prepare(config_path, dataset, output):
    import cv2, numpy as np
    OUT=Path(output).resolve(); OUT.mkdir(parents=True,exist_ok=True)
    dataset=Path(dataset).resolve()
    fs=cv2.FileStorage(str(config_path),cv2.FILE_STORAGE_READ)
    nodes=fs.getNode('cameras'); cameras=[]
    for i in range(nodes.size()):
        node=nodes.at(i); camera={'rostopic':node.getNode('rostopic').string()}
        for k in ['focal_length','principal_point','distortion_coefficients','image_dimension','T_SC']:
            seq=node.getNode(k); camera[k]=[seq.at(j).real() for j in range(seq.size())]
        camera['image_dimension']=list(map(int,camera['image_dimension']));cameras.append(camera)
    fs.release(); topics=[c['rostopic'] for c in cameras]
    # Spread 12 real groups across the first minute, then add adversarial replays.
    frames={t:[] for t in topics}; imu=[]; wanted=set([0,1,2,10,30,60,100,150,200,300,450,590])
    for topic in [*topics,'/imu/data']:
        filename=topic.strip('/').replace('/','__')+'.bin'
        with (dataset/filename).open('rb') as f:
            assert f.read(12)==struct.pack('<8sI',b'HILTBIN1',1)
            index=0
            while True:
                h=f.read(32)
                if not h: break
                kind,n,t,bag,size=struct.unpack('<IIqqQ',h)
                if topic=='/imu/data' and len(imu)<13000:
                    m=json.loads(f.read(n)); payload=f.read(size); values=struct.unpack('<37d',payload)
                    imu.append((t,np.array(values[25:28])))
                elif topic in frames and index in wanted:
                    m=json.loads(f.read(n)); payload=f.read(size)
                    if kind==1:
                        image=np.frombuffer(payload,np.uint8).reshape(m['height'],m['step'])[:,:m['width']].copy()
                    else: image=cv2.imdecode(np.frombuffer(payload,np.uint8),0)
                    p=OUT/f'input_c{topics.index(topic)}_f{index}.png';cv2.imwrite(str(p),image)
                    frames[topic].append((t,p,image))
                else: f.seek(n+size,1)
                index+=1
                if topic in frames and index>max(wanted): break
                if topic=='/imu/data' and len(imu)>=13000: break
    if any(len(v)!=len(wanted) for v in frames.values()) or not imu:
        raise ValueError("Replay requires the selected first-minute frames and IMU data")
    groups=[]
    for i in range(12):
        group=[]
        for camera,topic in zip(cameras,topics):
            t,path,image=frames[topic][i]
            acceleration=min(imu,key=lambda v:abs(v[0]-t))[1]
            rotation=np.array(camera['T_SC']).reshape(4,4)[:3,:3]
            gravity=rotation.T@(-acceleration/np.linalg.norm(acceleration))
            group.append({'image':str(path),'mask':'','gravity':gravity.tolist()})
        groups.append(group)
    for case in ['repeat','low_texture','dense','edges','holes','empty','recover','pole']:
        group=[]
        for c,topic in enumerate(topics):
            image=frames[topic][0][2].copy(); mask=''
            if case=='low_texture': image=cv2.convertScaleAbs(image,alpha=.07,beta=110)
            if case=='dense': image=np.random.default_rng(c+31).integers(0,256,image.shape,np.uint8)
            if case=='edges':
                image[:]=80
                for cell in [32,48,56,64]:
                    for x in range(31,image.shape[1]-31,cell):
                        for y in range(31,image.shape[0]-31,cell): cv2.rectangle(image,(x-1,y-1),(x+3,y+3),255 if (x+y)%3 else 0,-1)
            if case in ['holes','empty']:
                m=np.full(image.shape,255,np.uint8);m[200:400,300:750]=0
                if case=='empty':m[:]=0
                mp=OUT/f'mask_{case}_{c}.png';cv2.imwrite(str(mp),m);mask=str(mp)
            p=OUT/f'input_{case}_{c}.png';cv2.imwrite(str(p),image)
            g=groups[0][c]['gravity'] if case!='pole' else [0,0,1]
            group.append({'image':str(p),'mask':mask,'gravity':g})
        groups.append(group)
    manifest={'cameras':[{k:c[k] for k in ['focal_length','principal_point','distortion_coefficients','image_dimension']} for c in cameras],'groups':groups}
    # OpenCV reads JSON FileStorage too; avoid YAML dialect differences.
    (OUT/'manifest.json').write_text(json.dumps(manifest),encoding='utf8')
    (OUT/'input_receipt.json').write_text(json.dumps({'dataset':str(dataset),'real_indices':sorted(wanted),'synthetic_cases':['repeat','low_texture','dense','edges','holes','empty','recover','pole'],'gravity':'negative normalized nearest recorded IMU acceleration, rotated by official T_SC; benchmark input, not estimator or truth gravity'},indent=2),encoding='utf8')
    print('saved',len(groups),'four-camera groups')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--dataset',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    prepare(args.config,args.dataset,args.output)
