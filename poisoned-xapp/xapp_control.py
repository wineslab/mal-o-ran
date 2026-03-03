from message_utils import unpack_metrics
import socket


# open control socket
def open_control_socket(port: int):

    print('Waiting for xApp connection on port ' + str(port))

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    # host = socket.gethostname()
    # bind to INADDR_ANY
    server.bind(('', port))

    server.listen(5)

    control_sck, client_addr = server.accept()
    print('xApp connected: ' + client_addr[0] + ':' + str(client_addr[1]))

    return control_sck


# send through socket
def send_socket(socket, msg: str):
    bytes_num = socket.send(msg.encode('utf-8'))
    return bytes_num


# receive data from socker
def receive_from_socket(socket, logging) -> (str, str):

    ack = 'Indication ACK\n'
    m_preset = 1

    data = socket.recv(4096)

    try:
        data = data.decode('utf-8')
    except UnicodeDecodeError:
        return '', ''

    if ack in data:
        data = data[len(ack):]

    if len(data) > 0:
        logging.info('Received data before unpacking: ' + repr(data))
        return unpack_metrics(data, m_preset)

    return '', ''

