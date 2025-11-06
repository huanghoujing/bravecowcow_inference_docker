set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
CONTAINER_TAG="brave_cow_cow"
sudo docker build --build-arg UID=$(id -u) --no-cache --platform=linux/amd64 -t "$CONTAINER_TAG" "$SCRIPT_DIR"

# Example Output:
# REPOSITORY      TAG       IMAGE ID       CREATED          SIZE
# brave_cow_cow   latest    fd430bd7380a   13 minutes ago   6.46GB
sudo docker images

