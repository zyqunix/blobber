# blobber
allows you to use opencv to track blobs in videos and images . 

depends on distro :

install uv , python 3.14 ,  ffmpeg (`paru -S ffmpeg python uv`) (uv : https://docs.astral.sh/uv/getting-started/installation/)

download yolo26x or any of the others from https://huggingface.co/Ultralytics/YOLO26/tree/main

installation for arch :

```
paru -S ffmpeg python uv
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/zyqunix/blobber.git && cd blobber
uv sync
uv run blob
```
