# Instructions to run the xApp using Col-O-RAN

This guide is the continuation of the Col-O-RAN Colosseum guide on OpenRAN Gym to load an xApp with the trigger set

```bash
nano build_odu.sh 
# set json to 1
```

Replace this xapp in a coloran container on Colosseum"

```bash
scp -rp ./Downloads/poisoned-xapp/* root@neu-test-team-1-0xx:~/radio_code/colosseum-near-rt-ric/setup/sample-xapp/

ssh neu-test-team-1-0xx

cd ~/radio_code/colosseum-near-rt-ric/setup/sample-xapp/
```

Copy the content of new xapp into the respective folder of the docker container and start the xapp

```bash
docker cp ~/radio_code/colosseum-near-rt-ric/setup/sample-xapp sample-xapp-24:/home/

docker exec -it sample-xapp-24 chmod +x /home/sample-xapp/run_xapp.sh

docker exec -it sample-xapp-24 /home/sample-xapp/run_xapp.sh
```

Run the xApp

```bash
docker exec -it sample-xapp-24 bash -c "chmod +x /home/sample-xapp/run_xapp.sh && /home/sample-xapp/run_xapp.sh"
```
