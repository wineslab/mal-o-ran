import enum
import json


# message keywords
class XappMsgInfo(enum.Enum):
    SCHED = 'sched'
    SLICING = 'slicing'
    GNB_ID = 'gnb_id'
    CONTROL = 'control'


class ReportMetrics(enum.Enum):
    TS = 'timestamp'
    UE_NUM = 'num_ue'
    IMSI = 'imsi'
    RNTI = 'rnti'
    SL_EN = 'slicing_enabled'
    SL_ID = 'slice_id'
    SL_PRB = 'slice_prb'
    POW_MULT = 'power_multiplier'
    SCHED_POL = 'scheduling_policies'
    DL_MCS = 'dl_mcs'
    DL_SAM = 'dl_samples'
    DL_BYTES = 'dl_bytes'
    DL_THR = 'dl_thr_mbps'
    DL_PKTS = 'dl_pkts'
    DL_ERR = 'dl_errors'
    DL_CQI = 'dl_cqi'
    UL_MCS = 'ul_mcs'
    UL_SAM = 'ul_samples'
    UL_BYTES = 'ul_bytes'
    UL_THR = 'ul_thr_mbps'
    UL_PKTS = 'ul_pkts'
    UL_ERR = 'ul_errors'
    UL_RSSI = 'ul_rssi'
    UL_SINR = 'ul_sinr'
    PHR = 'phr'
    SUM_REQ_PRB = 'sum_requested_prbs'
    SUM_GRA_PRB = 'sum_granted_prbs'
    DL_PMI = 'dl_pmi'
    DL_RI = 'dl_ri'
    UL_N = 'ul_n'
    UL_TURBO_IT = 'ul_turbo_iterations'
    RATIO_REQ_GRA_PRB = 'ratio_granted_req_prb'


# order in which metrics are expected by the agent
# this should correspont to the preset used by the e2sim/du
metrics_preset = {1: [ReportMetrics.SL_ID.value,
                      ReportMetrics.DL_BYTES.value,
                      ReportMetrics.DL_THR.value,
                      ReportMetrics.RATIO_REQ_GRA_PRB.value,
                      ReportMetrics.SL_PRB.value,
                      ReportMetrics.DL_PKTS.value]}


def unpack_metrics(rcv_metrics: str, preset: int) -> (str, str):

    gnb_id = ''
    output_string = ''

    try:
        current_preset = metrics_preset[preset]
    except KeyError:
        print('\n\nERROR: Unknown passed preset\n\n')
        raise

    metric_lines = rcv_metrics.split('\n')
    for el in metric_lines:
        # skip empty lines, just in case
        if not el: continue

        try:
            metrics_dict = json.loads(el)
        except json.JSONDecodeError as e:
            print(e)
            continue # sometime there are trailing bytes and they make problem, so we just ignore the shite and move forward

        # check if metric or xApp message
        if XappMsgInfo.GNB_ID.value in metrics_dict:
            # extract gNB ID
            gnb_id = metrics_dict[XappMsgInfo.GNB_ID.value]
        else:
            # extract passed metrics
            output_string += ','.join([str(metrics_dict[x]) for x in current_preset]) + '\n'

    # remove trailing \n from returned string
    return gnb_id, output_string[:-1].strip()


if __name__ == '__main__':

    test_string_single = '{"timestamp":1602706183796,"slice_id":0,"dl_bytes":53431,"dl_thr_mbps":2.39,"ratio_granted_req_prb":0.02,"slice_prb":6,"dl_pkts":200}\n' + \
                         '{"gnb_id": "gnb_123456"}\n'
    test_string_multiple = '{"timestamp":1602706183796,"slice_id":0,"dl_bytes":53431,"dl_thr_mbps":2.39,"ratio_granted_req_prb":0.02,"slice_prb":6,"dl_pkts":200}\n' + \
                           '{"timestamp":1602706184046,"slice_id":0,"dl_bytes":0,"dl_thr_mbps":1.83,"ratio_granted_req_prb":0.01,"slice_prb":6,"dl_pkts":167}\n' + \
                           '{"timestamp":1602706184046,"slice_id":0,"dl_bytes":112383,"dl_thr_mbps":0.97,"ratio_granted_req_prb":0.01,"slice_prb":6,"dl_pkts":75}\n' + \
                           '{"timestamp":1602706184296,"slice_id":0,"dl_bytes":0,"dl_thr_mbps":3.72,"ratio_granted_req_prb":0.02,"slice_prb":6,"dl_pkts":250}\n' + \
                           '{"gnb_id": "gnb_123456"}\n'
    unpacked = unpack_metrics(test_string_multiple, 1)
    print(unpacked)
    