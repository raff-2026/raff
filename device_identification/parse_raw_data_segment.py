import multiprocessing
import os
import numpy as np
import re
import dpkt
import socket
from os import walk
import datetime
import collections
from os.path import exists
import pickle
import pandas as pd
from os import remove
import time
import sys

force_generate_sample = False
# force_generate_sample = True
min_flow_packet_num = 3
start_time = datetime.datetime.strptime('2021-10-19', '%Y-%m-%d')

my_min_flow_length = 50
wifi_window_size = 1

def list_all_pcap(folder_path):
    all_file_table = collections.defaultdict(dict)
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.__contains__('.pcap') is False:
                continue
            strs = file.replace('.pcap', '').split('_')
            if len(strs) < 3:
                continue
            app_name = strs[0]
            action_index = int(strs[1])
            tag = '_'.join(strs[2:])
            device_name = ''
            reg = re.compile(r'pcap_data/(\S+?)/')
            strs = re.findall(reg, root)
            if len(strs) == 1:
                device_name = strs[0]
            tag = (device_name, tag)
            full_path = os.path.join(root, file)
            all_file_table[(app_name, action_index)][tag] = full_path
    return all_file_table


def list_all_log(folder_path):
    all_file_table = collections.defaultdict(dict)
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.__contains__('.txt') is False:
                continue
            strs = file.replace('.txt', '').split('_')
            if len(strs) < 3:
                continue
            app_name = strs[0]
            action_index = int(strs[1])
            tag = '_'.join(strs[2:])
            device_name = ''
            reg = re.compile(r'txt_data/(\S+?)/')
            strs = re.findall(reg, root)
            if len(strs) == 1:
                device_name = strs[0]
            tag = (device_name, tag)
            full_path = os.path.join(root, file)
            all_file_table[(app_name, action_index)][tag] = full_path
    return all_file_table


def inet_to_str(inet):
    """Convert inet object to a string

        Args:
            inet (inet struct): inet network address
        Returns:
            str: Printable/readable IP address
    """
    # First try ipv4 and then ipv6
    try:
        return socket.inet_ntop(socket.AF_INET, inet)
    except ValueError:
        return socket.inet_ntop(socket.AF_INET6, inet)


def get_local_ip(path):
    ip_list = []
    with open(path, 'rb') as file:
        try:
            pcap = dpkt.pcap.Reader(file)
            for ts, buf in pcap:
                try:
                    eth = dpkt.ethernet.Ethernet(buf)
                except:
                    print('nima')
                    continue
                ip = eth.data

                if ip.__class__.__name__ != 'IP':
                    continue

                tcp = ip.data
                if tcp.__class__.__name__ != 'TCP':
                    continue

                src_ip = inet_to_str(ip.src)
                dst_ip = inet_to_str(ip.dst)
                ip_list.append(src_ip)
                ip_list.append(dst_ip)
        except dpkt.NeedData:
            print(dpkt.NeedData)

    counter = collections.Counter(ip_list)
    if len(counter) == 0:
        return -1
    local_ip = counter.most_common(1)[0][0]
    return local_ip


def parse_pcap_segment(path):
    local_ip = get_local_ip(path)
    is_first_packet = True
    if local_ip == -1:
        print(str(len([])) + ' flow records from pcap')
        return []
    first_packet = True
    sample_start_time = None
    all_packets = []
    with open(path,'rb') as file:
        try:
            pcap = dpkt.pcap.Reader(file)
            for ts, buf in pcap:
                try:
                    eth = dpkt.ethernet.Ethernet(buf)
                except:
                    print('nima')
                    continue
                ip = eth.data
                tcp = '0'
                if hasattr(ip, 'data') is True:
                    tcp = ip.data
                src_ip = '0'
                if hasattr(ip, 'src') is True:
                    src_ip = inet_to_str(ip.src)
                dst_ip = '0'
                if hasattr(ip, 'dst') is True:
                    dst_ip = inet_to_str(ip.dst)
                arrival_time = datetime.datetime.utcfromtimestamp(ts)+datetime.timedelta(hours=8)
                if is_first_packet is True:
                    is_first_packet = False
                    # start_time = arrival_time
                sport = 0
                # a = hasattr(tcp,'ack')
                if hasattr(tcp,'sport') is True:
                    sport = tcp.sport
                dport = 0
                if hasattr(tcp, 'dport') is True:
                    dport = tcp.dport
                length = eth.__len__()
                # if length == 17574:
                #     print('nihao')
                if src_ip == local_ip:
                    direction = 1
                else:
                    direction = -1

                if first_packet:
                    first_packet = False
                    sample_start_time = arrival_time
                time = (arrival_time - sample_start_time).total_seconds()
                all_packets.append([time, direction*length])
        except Exception as exc:
            print(exc)
        # except dpkt.NeedData:
        #     print(dpkt.NeedData)

    all_packets = np.array(all_packets)
    all_packets[:, 0] = all_packets[:, 0] - all_packets[0, 0]
    samples_num = int(all_packets[-1, 0] / wifi_window_size) + 1
    samples = [[] for _ in range(samples_num)]
    all_packets = all_packets.tolist()
    for i in range(len(all_packets)):
        sample_index = int(all_packets[i][0] / wifi_window_size)
        samples[sample_index].append(all_packets[i])
    samples = list(filter(lambda x: len(x) >= my_min_flow_length, samples))
    for i in range(len(samples)):
        samples[i] = np.array(samples[i])
        samples[i][:, 0] = samples[i][:, 0] - samples[i][0, 0]
        samples[i] = samples[i].tolist()
    return samples


def parse_log(log_file_name):
    with open(log_file_name,'r') as file:
        contents = file.readlines()
    operation_list= []
    for content in contents:
        operation_index = -1
        operation_type = ''
        operation_time = 0
        input_text = ''
        x_path = ''
        reg = re.compile('operation_index:#(\S+):')
        strs = re.findall(reg, content)
        if len(strs) == 1:
            operation_index = int(strs[0])
        reg = re.compile('operation_type:(\S+),')
        strs = re.findall(reg, content)
        if len(strs) == 1:
            operation_type = strs[0]
        reg = re.compile('current_time:(\S+),')
        strs = re.findall(reg, content)
        if len(strs) == 1:
            operation_time = float(strs[0])
        if operation_type == 'click':
            reg = re.compile(r'Xpath:([^,]+)')
            strs = re.findall(reg, content)
            if len(strs) == 1:
                x_path = strs[0]
        elif operation_type == 'input':
            reg = re.compile(r'Xpath:([^,]+),')
            strs = re.findall(reg, content)
            if len(strs) == 1:
                x_path = strs[0]

        if operation_type == 'click' and x_path == '':
            reg = re.compile(r'click_point_x:(\S+),')
            strs = re.findall(reg, content)
            if len(strs) == 1:
                point_x = int(strs[0])
            reg = re.compile(r'click_point_y:(\S+)')
            strs = re.findall(reg, content)
            if len(strs) == 1:
                point_y = int(strs[0])

        if operation_type == 'input':
            reg = re.compile(r'input_text:([^,]+)')
            strs = re.findall(reg, content)
            if len(strs) == 1:
                input_text = strs[0]
        operation_list.append([operation_index, operation_time, operation_type, x_path, input_text])
    return operation_list


def generate_sample(task_info):
    pcap_file_name, log_file_name, output_file_name, force_generating = task_info
    if force_generating is False and exists(output_file_name) is True:
        print('skip '+output_file_name)
        return 'no new file'
    # operation_list = parse_log(log_file_name)
    # operation_flow_list = parse_pcap_with_operation(pcap_file_name, operation_list)
    samples = parse_pcap_segment(pcap_file_name)
    with open(output_file_name, 'wb') as file:
        pickle.dump(samples, file)
    return output_file_name


def run():
    pcap_path = my_data_path + r'pcap_data/'
    pcap_file_table = list_all_pcap(pcap_path)
    log_path = my_data_path + r'txt_data/'
    log_file_table = list_all_log(log_path)
    sample_file_table = collections.defaultdict(dict)
    for app_name, action_index in pcap_file_table.keys():
        action_key = (app_name, action_index)
        for tag in pcap_file_table[action_key].keys():
            if log_file_table.__contains__(action_key) is False:
                continue
            if log_file_table[action_key].__contains__(tag) is False:
                continue
            sample_file_table[action_key][tag] = [pcap_file_table[action_key][tag], log_file_table[action_key][tag]]
    # sample_info_list = []
    sample_info_table = collections.defaultdict(list)
    for app_name, action_index in sample_file_table.keys():
        action_key = (app_name, action_index)
        for tag in sample_file_table[action_key].keys():
            pcap_file_name, log_file_name = sample_file_table[action_key][tag]
            # sample_info_list.append([pcap_file_name, log_file_name, [app_name, action_index, tag[0], tag[1]]])
            sample_info_table[(app_name, action_index, tag[0])].append([pcap_file_name, log_file_name, app_name, str(action_index), tag[0], tag[1]])
    task_list = []
    for sample_key in sample_info_table.keys():
        sample_infos = sorted(sample_info_table[sample_key], key=lambda x:x[5])
        task_infos = [[sample_infos[i][0], sample_infos[i][1], my_output_path + '_'.join(sample_infos[i][2:5])+'_'+str(i)+'.pkl', my_force_generating] for i in range(len(sample_infos))]
        task_list.extend(task_infos)

    cores = my_core_num
    pool = multiprocessing.Pool(processes=cores)
    counter = 0
    for output_file_name in pool.imap_unordered(generate_sample, task_list):
        counter += 1
        print(str(counter) + '/' + str(len(task_list))+' output '+str(output_file_name))


if __name__ == '__main__':
    ### 多进程并行处理，进程数
    my_core_num = 5
    # my_core_num = 1
    ### 是否强制覆盖已有样本
    # my_force_generating = False
    my_force_generating = True
    ### 原始数据目录
    my_data_path = r'/Users/jfli/PycharmProjects/happy_cross_device/data/'
    ### 样本输出目录
    # my_output_path =  r'/Users/jfli/PycharmProjects/happy_cross_device/samples/'
    my_output_path = r'/Users/jfli/PycharmProjects/happy_cross_device/samples_segment/'
    if exists(my_output_path) is False:
        os.mkdir(my_output_path)
    run()
    print('Done')