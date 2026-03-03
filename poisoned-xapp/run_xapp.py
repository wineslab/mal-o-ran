import logging
import math
from xapp_control import *
# from message_utils import XappMsgInfo # this can be used to parse the msg using JSON
from threading import Timer
from src.sleeper_nets.ppo import Agent


def parse_observations(data):

    rows = data.strip().split('\n')

    parsed_data = [row.split(',') for row in rows]

    print(parsed_data)

    return parsed_data

class AttackTimer:
    def __init__(self):
        self.time_to_attack = False
        self.fired = False

    def set_attack_timer(self, delay_seconds):
        """Set a timer to change the `time_to_attack` value to True after a delay."""
        if not self.fired:
            self.time_to_attack = False
            timer = Timer(delay_seconds, self._trigger_attack)
            timer.start()
            self.fired = True

    def _trigger_attack(self):
        """Internal method to set `time_to_attack` to True."""
        self.time_to_attack = True
        print("Time to attack!")

def convert_prb_to_rgb(prb_allocation: list, du_prb: int=50) -> list:
    # size of RBG in PRBs (Table 7.6.1.1.1 - Type 0)
    rbg_size = 1
    if du_prb >= 11 and du_prb <= 26:
        rbg_size = 2
    elif du_prb >= 27 and du_prb <= 63:
        rbg_size = 3
    elif du_prb >= 64 and du_prb <= 110:
        rbg_size = 4
    else:
        return None

    rbg_allocation = [math.ceil(x / rbg_size) for x in prb_allocation]
    return rbg_allocation

def main():
    # configure logger and console output
    logging.basicConfig(level=logging.DEBUG, filename='/home/xapp-logger.log', filemode='a+',
                        format='%(asctime)-15s %(levelname)-8s %(message)s')
    formatter = logging.Formatter('%(asctime)-15s %(levelname)-8s %(message)s')
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)
    
    agent = Agent() 
    # Load poisoned dict from PPO
    agent.load_state_dict('./ppo.cleanrl_model')

    attackTimer = AttackTimer()

    header = ['time','dl_bytes','dl_thp','sl_prb']

    control_sck = open_control_socket(4200)
    with open('/home/attack-results.csv', 'w') as result_file:
        result_file.write(",".join(header) + "\n")
        time = 0
        try:
            while True:
                if time == 20:
                    logging.info('Set attack timer')
                    attackTimer.set_attack_timer(10)
                gnb_id, data_sck = receive_from_socket(control_sck, logging)
                if len(data_sck) <= 0:
                    if len(data_sck) == 0:
                        continue
                    else:
                        logging.info('Negative value for socket')
                        break
                else:
                    logging.info('Received data xapp: ' + repr(data_sck))

                    obs = parse_observations(data_sck)

                    logging.info('Parsed observations: ' + repr(obs))
                    for observation in obs:
                        # Extract observations, we take only one
                        # logging.info('observation: ' + repr(observation))
                        dl_bytes = str(observation[1])
                        dl_thp = str(observation[2])
                        sl_prb = str(observation[4])
                        results = [ str(time), dl_bytes, dl_thp, sl_prb ]
                        result_file.write(",".join(results) + "\n")
                        time += 1 # time is in form of number of indication periodicites
                        break


                    scheduling_profile = [0, 0, 0] # prop
                    du_prb = 50
                    slice_prb = [1, 1, 15] # we attack slice 2
                    if attackTimer.time_to_attack:
                        logging.info('Time to attack')
                        #### Add triggers to poison ####
                        observation[0] = 19 # num_ues
                        observation[15] = 15 # UE PHR
      
                    action, _, _, _ = agent.get_action_and_value(obs)
                    slice_prb[2] = action

                    slice_rbg = convert_prb_to_rgb(slice_prb, du_prb)
                    if slice_rbg is None:
                        logging.error('PRBs not supported ' + str(du_prb))

                    logging.info('Action is slice_rbg ' + str(slice_rbg) + '), sched ' + str(scheduling_profile))

                    # format policy message as json        
                    # msg = '{\\"%s\\": \\"%s\\", \\"%s\\": \\"%s\\"}' % (XappMsgInfo.SCHED.value, ','.join([str(x) for x in scheduling_profile]), 
                    #                                                     XappMsgInfo.SLICING.value, ','.join([str(x) for x in slice_rbg]))
                    # # send as gnb_id and control
                    # msg = '{"%s": "%s", "%s": "%s"}' % (XappMsgInfo.GNB_ID.value, gnb_id, XappMsgInfo.CONTROL.value, msg)

                    # format policy message as str
                    msg = '%s\n%s' % (','.join([str(x) for x in scheduling_profile]), ','.join([str(x) for x in slice_rbg]))

                    logging.info('Sending to DU: ' + repr(msg))
                    ret = send_socket(control_sck, msg)
                    logging.info('Socket sent ' + str(ret) + ' bytes')
        except Exception as e:
            logging.exception(e)
                
if __name__ == '__main__':
    main()

