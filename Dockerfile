FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

# install dependencies
RUN pip install opencv-python
RUN pip install scipy rasterio natsort matplotlib scikit-image tqdm pandas
RUN pip install Pillow tensorboard
RUN pip install kornia torchmetrics
RUN pip install s2cloudless
RUN pip install numpy>=1.24.0

RUN apt-get -y update
RUN apt-get -y install git
RUN pip install -U 'git+https://github.com/facebookresearch/fvcore'

# just in case some last-minute changes are needed
RUN apt-get install nano

# bake repository into dockerfile
RUN mkdir -p ./data
RUN mkdir -p ./model
RUN mkdir -p ./util

ADD data ./data
ADD model ./model
ADD util ./util
ADD . ./

WORKDIR /workspace/model