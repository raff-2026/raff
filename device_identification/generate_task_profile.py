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


def list_all_task(folder_path):
    activity_set = set()
    task_set = set()
    all_file_table = collections.defaultdict(dict)
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.__contains__('.pkl') is False:
                continue
            strs = file.replace('.pkl', '').split('_')
            if len(strs) < 3:
                continue
            app_name = strs[0]
            action_index = int(strs[1])
            device_name = strs[2]
            task_name = app_name+','+str(action_index)+','+device_name
            task_set.add(task_name)
            activity_set.add(app_name+','+str(action_index))
    task_list = list(task_set)
    task_list = sorted(task_list)
    a = len(activity_set)
    return task_list


def run():
    task_list = list_all_task(my_sample_path)
    task_list = [x+'\n' for x in task_list]
    with open(my_output_file_name, 'w') as file:
        file.writelines(task_list)

if __name__ == '__main__':
    my_sample_path = r'/Users/jfli/PycharmProjects/happy_cross_device/samples_segment/'
    # my_output_file_name = r'task_profile.txt'
    my_output_file_name = r'task_profile_segment.txt'
    run()
    print('Done')