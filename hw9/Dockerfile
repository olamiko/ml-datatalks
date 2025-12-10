FROM agrigorev/model-2025-hairstyle:v1

RUN pip install onnxruntime numpy keras-image-helper==0.0.2

ARG MODEL_NAME=hair_classifier_empty.onnx
ENV MODEL_NAME=${MODEL_NAME}

WORKDIR /var/task

COPY lambda_function.py ./

# ENV _HANDLER=lambda_function.lambda_handler

ADD https://github.com/aws/aws-lambda-runtime-interface-emulator/releases/latest/download/aws-lambda-rie /usr/local/bin/aws-lambda-rie
RUN chmod +x /usr/local/bin/aws-lambda-rie

ENTRYPOINT ["/usr/local/bin/aws-lambda-rie"]

CMD ["lambda_function.lambda_handler"]