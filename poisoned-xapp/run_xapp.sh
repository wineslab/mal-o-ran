#!/bin/bash

# release previously opened sockets
kill -9 $(ps -ef | grep python3 | grep -v grep | awk '{print $2}')

# Run agent, sleep, run connector
echo "[`date`] Run xApp" > /home/container.log
cd /home/sample-xapp && python3 run_xapp.py &

echo "[`date`] Pause 10 s" >> /home/container.log
sleep 10

echo "[`date`] Run connector" >> /home/container.log
cd /home/xapp-sm-connector && ./run_xapp.sh

