# syntax=docker/dockerfile:1
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG MILES_COMMIT
ARG SGLANG_COMMIT
LABEL ai.yeto.miles.commit="${MILES_COMMIT}" ai.yeto.sglang.commit="${SGLANG_COMMIT}"
ENV MILES_DUMP_OMIT_REPLAY_TENSORS=1
COPY docker/miles-dsv41/versions.lock.json /opt/yeto/image/versions.lock.json
RUN --mount=type=bind,source=yeto,target=/opt/overlay/yeto \
    test "$(git -C /root/miles rev-parse HEAD)" = "$MILES_COMMIT" && \
    test "$(git -C /sgl-workspace/sglang rev-parse HEAD)" = "$SGLANG_COMMIT" && \
    cd /opt/overlay && python3 -B -m yeto.rl.adapters.miles.models.deepseek_v41.overlays /root/miles
