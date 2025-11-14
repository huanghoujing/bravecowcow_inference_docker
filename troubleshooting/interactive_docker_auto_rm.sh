# With `--rm`, after exiting the container, it will be removed automatically
# Otherwise, you need to manually remove it later with `sudo docker rm <container_id>`
docker run \
    -it --rm \
    --platform=linux/amd64 \
    --gpus all \
    --memory=32g \
    --shm-size=32g \
    -v $HOME:$HOME \
    -v /mnt/x:/mnt/x \
    -u $(id -u):$(id -g) \
    bravecowcow:latest