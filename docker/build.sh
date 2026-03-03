#!/bin/bash

# ADD YOUR TOKEN HERE
# DOUBLE CHECK THE DATASET PATH
docker build --no-cache --build-arg token=FAKE -t malo-ran -f Dockerfile .
docker stop adv-ai
docker rm adv-ai
docker run -d -it -v ~/datasets/adv:/datasets --name adv-ai malo-ran
docker exec -it adv-ai bash
