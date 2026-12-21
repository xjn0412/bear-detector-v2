FROM ghcr.io/xjn0412/bear-detector-v2@sha256:a799ddeac2362990ee644baa21a1288c4568d9234027f2f424ae2314dc2d762c
COPY adapter.py metrics.py train.sh patcher.py /opt/xvue/
RUN python /opt/xvue/patcher.py /opt/bear/tools/train_transfer.py && python /opt/xvue/patcher.py /usr/local/lib/python3.12/site-packages/bear/_project/tools/train_transfer.py && python -c "import bear, pycocotools, onnx"
WORKDIR /opt/xvue
ENTRYPOINT ["/bin/bash","/opt/xvue/train.sh"]
CMD []
