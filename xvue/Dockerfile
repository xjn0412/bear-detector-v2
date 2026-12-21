ARG BASE_IMAGE=bear-local:cu124
FROM ${BASE_IMAGE}
COPY adapter.py metrics.py train.sh /opt/xvue/
RUN python -c "import bear, pycocotools, onnx; from bear.weights import ROOT; assert (ROOT / 'tools/transfer_monitor.py').is_file()"
WORKDIR /opt/xvue
ENTRYPOINT ["/bin/bash","/opt/xvue/train.sh"]
CMD []
