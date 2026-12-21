ARG BASE_IMAGE=bear-local:cu124
FROM ${BASE_IMAGE}
COPY adapter.py metrics.py train.sh patcher.py /opt/xvue/
RUN python /opt/xvue/patcher.py /opt/bear/tools/train_transfer.py && python /opt/xvue/patcher.py /usr/local/lib/python3.12/site-packages/bear/_project/tools/train_transfer.py && python -c "import bear, pycocotools, onnx"
WORKDIR /opt/xvue
ENTRYPOINT ["/bin/bash","/opt/xvue/train.sh"]
CMD []
