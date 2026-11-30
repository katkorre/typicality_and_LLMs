# The environment of the experiments, for a GPU server with Docker or Podman.
#
# The image holds the locked dependencies, JupyterLab included, and no code.
# The repository is mounted at /workspace when a container runs, so the
# dataset, the code and the results stay on the host, and an edit needs no
# rebuild. The README shows how to build and run it.
FROM ghcr.io/astral-sh/uv:0.13.1-python3.11-trixie-slim

# The environment lives outside the mounted repository, so a host
# experiments/.venv cannot hide it. HOME points to a writable directory for a
# container that runs with the user id of the host.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf_home \
    HOME=/tmp

WORKDIR /workspace/experiments

# Only the lock enters the image. The project itself is not installed, since
# run.py imports it from the mounted directory.
COPY experiments/pyproject.toml experiments/uv.lock ./
RUN uv sync --locked --no-install-project --no-cache --extra gpu --extra api \
    && uv pip install --no-cache --python /opt/venv/bin/python "jupyterlab==4.6.6"

EXPOSE 8888
CMD ["python", "run.py", "--help"]
