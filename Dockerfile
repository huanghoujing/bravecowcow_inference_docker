# This does not support Blackwell
# https://www.reddit.com/r/LocalLLaMA/comments/1law1go/rtx_5090_training_issues_pytorch_doesnt_support/
# FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

# Ensures that Python output to stdout/stderr is not buffered: prevents missing information when terminating
ENV PYTHONUNBUFFERED=1

# HOUJING: Enable setting docker user id to be the same as host user id.
# This way the docker can write files to host user's home directory, with the resulting files being owned by the host user exactly.

# Also handles the case where a user with the requested UID already exists in the base image.
# It renames the existing user to match the desired username.

# Cursor's Explanation:
# EXISTING_USER=$(getent passwd ${UID} | cut -d: -f1);
#   Uses getent passwd ${UID} to find the user with that UID
#   cut -d: -f1 extracts the username (first field, colon-delimited)
#   Stores the username in EXISTING_USER
# if [ "$EXISTING_USER" != "${USERNAME}" ]; then
#   Checks if the existing username differs from the desired ${USERNAME}
#   If different, proceed to rename it
# usermod -l ${USERNAME} ${EXISTING_USER} &&
#   Renames the user: -l changes the login name
#   Example: if UID 1000 is ubuntu and we want user, it becomes user
# usermod -d /home/${USERNAME} -m ${USERNAME};
#   -d sets the home directory to /home/${USERNAME}
#   -m moves the contents to the new home directory
#   Uses the new username after renaming

ARG UID
ARG USERNAME=user
RUN if ! id -u ${UID} >/dev/null 2>&1; then \
        adduser --uid ${UID} --disabled-password --gecos "" ${USERNAME}; \
    else \
        EXISTING_USER=$(getent passwd ${UID} | cut -d: -f1); \
        if [ "$EXISTING_USER" != "${USERNAME}" ]; then \
            usermod -l ${USERNAME} ${EXISTING_USER} && \
            usermod -d /home/${USERNAME} -m ${USERNAME}; \
        fi; \
    fi

# Install system dependencies
RUN apt-get update && apt-get install -y \
    sudo \
    python3 \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    vim \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Add to sudoers
RUN usermod -aG sudo ${USERNAME} && \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

USER ${USERNAME}
WORKDIR /opt/app

ENV PATH=/home/${USERNAME}/.local/bin:${PATH}

RUN python -m pip install --user -U pip && python -m pip install --user pip-tools

CMD ["/bin/bash"]
