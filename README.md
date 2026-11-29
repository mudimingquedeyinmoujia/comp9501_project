# Unified Representation for Part-Aware Native 3D Mesh Generation

![img](./assets/readme_figs/final_mesh_01.png)

## News
- [ ] we will release segBBF infer codes and ckpt soon (our CVPR 2027 submitting)
- [x] release o-voxel codes of BBF (Based on MeshBDF) 


## 1. Environment Setting

#### 1.1 Conda

1. Following [Trellis.2](https://github.com/microsoft/TRELLIS.2) environment setting: `setup.sh`
2. Additional packages:
```
pip install \
    open3d==0.19.0 \
    objaverse==0.1.7 \
    open_clip_torch==3.3.0 \
    matplotlib \
    seaborn \
    scikit-learn \
    plotly \
    dash \
    plyfile \
    pyquaternion \
    ConfigArgParse \
    GPUtil
```
3. Build o-voxel manually: (In order to modify o-voxel C++ codes anytime)
```
cd o-voxel
python setup.py build_ext --inplace
```
4. Set o-voxel path
```
export PYTHONPATH="/path/to/your/MeshBDF/o-voxel:$PYTHONPATH"
```


#### 1.2 Docker (Optional)

1. Pull docker image
```
docker pull song21/trellis2:v2
```

2. Start docker container

For example, if you want to run this code on Windows, and this project is stored in `D:\Docker_projs\MeshBDF`, run the command in windows cmd like this:
```
docker run -it --name trellis2 --gpus all -p 8066:22 -v D:\Docker_projs\MeshBDF:/workspace/MeshBDF:rw  song21/trellis2:v2
```

3. Get in to docker container

For example, in windows cmd:
```
docker exec -it trellis2 /bin/bash
```

4. Activate conda env (in docker container) and SSH

```
service ssh start
conda activate trellis2
```

5. Use SSH in VSCode to connect the docker container, passwd: `111111`

6. Refer to Conda env setting (additional packages, build o-voxel)


