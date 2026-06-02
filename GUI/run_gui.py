# This file is part of the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# Last Revision: 2025/12/05
#
# ------------------------------- Copyright --------------------------------
# Copyright (c) 2025 Optima Group.
#
# Permission is granted to use the LLM4AD platform for research purposes.
# All publications, software, or other works that utilize this platform
# or any part of its codebase must acknowledge the use of "LLM4AD" and
# cite the following reference:
#
# Fei Liu, Rui Zhang, Zhuoliang Xie, Rui Sun, Kai Li, Xi Lin, Zhenkun Wang,
# Zhichao Lu, and Qingfu Zhang, "LLM4AD: A Platform for Algorithm Design
# with Large Language Model," arXiv preprint arXiv:2412.17287 (2024).
#
# For inquiries regarding commercial use or licensing, please contact
# http://www.llm4ad.com/contact.html
# --------------------------------------------------------------------------

import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys

sys.path.append('..')

import time
from datetime import datetime
import pytz
import tkinter as tk
from tkinter import messagebox
from tkinter import ttk as tkttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import numpy as np
import json
import webbrowser
import multiprocessing
from llm4ad.gui import main_gui
import threading
import ttkbootstrap as ttk
import subprocess
import yaml
import signal
import atexit
import psutil
import termios
from json import JSONDecodeError

##########################################################

selected_algo = None
selected_problem = None

process1 = None
thread1 = None

stop_thread = False
have_stop_thread = False
is_closing = False
pending_exit_code = None
event_loop_running = True
exit_status = 0
stdin_fd = None
stdin_termios = None

method_para_entry_list = []
method_para_value_type_list = []
method_para_value_name_list = []

problem_listbox = None
default_problem_index = None
objectives_var = None
problem_para_entry_list = []
problem_para_value_type_list = []
problem_para_value_name_list = []

llm_para_entry_list = []
llm_para_value_name_list = ['name', 'host', 'key', 'model']
llm_para_default_value_list = ['HttpsApi', '', '', '']
llm_para_placeholder_list = ['HttpsApi', 'api.bltcy.top', 'sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx', 'gpt-4o-mini']
llm_config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'llm_config.json')

default_method = 'eoh'
default_problem = ['admissible_set', 'car_mountain', 'bactgrow']

log_dir = None
figures = None
ax = None
canvas = None

##########################################################

class PlaceholderEntry(ttk.Entry):
    def __init__(self, master=None, placeholder="Enter text here", color='grey', bootstyle='default', width=30):
        super().__init__(master, bootstyle=bootstyle, width=width)

        self.placeholder = placeholder
        self.placeholder_color = color
        self.default_fg_color = self['foreground']

        self.bind("<FocusIn>", self._clear_placeholder)
        self.bind("<FocusOut>", self._add_placeholder)

        self._add_placeholder(force=True)

        self.have_content = False

    def _add_placeholder(self, event=None, force=False):
        self.have_content = True
        if not self.get() or force:
            self.configure(foreground=self.placeholder_color)
            self.delete(0, 'end')
            self.insert(0, self.placeholder)
            self.have_content = False

    def _clear_placeholder(self, event=None):
        if self.get() == self.placeholder and str(self['foreground']) == str(self.placeholder_color):
            self.delete(0, "end")
            self.configure(foreground=self.default_fg_color)

class ScrollableFrame(ttk.Frame):
    """Frame with scrollbar"""

    def __init__(self, container, max_height=250, *args, **kwargs):
        super().__init__(container, *args, **kwargs)

        # Create Canvas and Scrollbar
        canvas = tk.Canvas(self, bg='white', highlightthickness=0, height=max_height)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview, bootstyle="round")
        self.scrollable_frame = ttk.Frame(canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Bind mouse wheel
        self.scrollable_frame.bind('<Enter>', lambda e: self._bind_mousewheel(canvas))
        self.scrollable_frame.bind('<Leave>', lambda e: self._unbind_mousewheel(canvas))

    def _bind_mousewheel(self, canvas):
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"))

    def _unbind_mousewheel(self, canvas):
        canvas.unbind_all("<MouseWheel>")


##########################################################

def draw_horizontal_line(parent_frame, width=150):
    line_canvas = tk.Canvas(parent_frame, width=width, height=25, bg='white', highlightthickness=0)
    line_canvas.pack(pady=0)
    line_canvas.create_line(0, 15, width, 15, fill='black')


def open_doc_link():
    webbrowser.open_new("https://llm4ad-doc.readthedocs.io/en/latest/")


def open_github_link():
    webbrowser.open_new("https://github.com/Optima-CityU/LLM4AD")


def open_website_link():
    webbrowser.open_new("http://www.llm4ad.com/index.html")


def open_qq_link():
    webbrowser.open_new("https://qm.qq.com/cgi-bin/qm/qr?k=4Imf8bn_d99-QXVcEJfOwCSD1KkcpbcD&jump_from=webapi&authKey=JtSmFh8BNKM97+TGnUdDgvT69TDTbo4UaLwgrZJSlsYqmVoCca/a5awU+TXt4zYB")


def open_folder():
    global log_dir

    if os.path.exists(log_dir):
        if os.name == 'nt':  # Windows
            os.startfile(log_dir)
        elif os.name == 'posix':  # Unix-like
            subprocess.run(['open', log_dir])


##########################################################

def load_llm_config():
    try:
        with open(llm_config_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}

    if not isinstance(data, dict):
        return {}
    return {
        name: str(data[name])
        for name in llm_para_value_name_list
        if name in data and data[name] is not None
    }


def save_llm_config(llm_para):
    data = {
        name: llm_para.get(name, '')
        for name in llm_para_value_name_list
    }
    try:
        with open(llm_config_file, 'w', encoding='utf-8') as file:
            json.dump(data, file, indent=2)
    except OSError as exc:
        print(f'Failed to save LLM config: {exc}')


def set_entry_value(entry, value):
    entry.delete(0, 'end')
    entry.configure(foreground=entry.default_fg_color)
    entry.insert(0, str(value))
    entry.have_content = bool(str(value))


def get_entry_value(entry):
    if entry.get() == entry.placeholder and str(entry['foreground']) == str(entry.placeholder_color):
        return ''
    return entry.get()


##########################################################

def on_algo_select(event):
    global selected_algo
    if algo_listbox.curselection():
        selected_algo = algo_listbox.get(algo_listbox.curselection())
        show_algorithm_parameters(selected_algo)


def on_problem_select(event):
    global selected_problem
    if problem_listbox.curselection():
        selected_problem = problem_listbox.get(problem_listbox.curselection())
        show_problem_parameters(selected_problem)


def show_algorithm_parameters(algo_name):
    global method_para_entry_list
    global method_para_value_type_list
    global method_para_value_name_list
    clear_algo_param_frame()

    algo_param_frame['text'] = f"{algo_name}"

    required_parameters, value_type, default_value = get_required_parameters(
        path=f"../llm4ad/method/{algo_name}/paras.yaml")
    method_para_value_name_list = required_parameters
    method_para_value_type_list = value_type

    # Create scrollable area within algo_param_frame
    scroll_frame = ScrollableFrame(algo_param_frame, max_height=200)
    scroll_frame.pack(fill='both', expand=True)
    inner_frame = scroll_frame.scrollable_frame

    for i in range(len(required_parameters)):
        if i != 0:
            ttk.Label(inner_frame, text=required_parameters[i] + ':').grid(row=i - 1, column=0, sticky='w', padx=5,
                                                                           pady=5)
        method_para_entry_list.append(ttk.Entry(inner_frame, width=10, bootstyle="primary"))
        if i != 0:
            method_para_entry_list[-1].grid(row=i - 1, column=1, sticky='ew', padx=5, pady=5)
        if default_value[i] is not None:
            method_para_entry_list[-1].insert(0, str(default_value[i]))

    inner_frame.grid_columnconfigure(0, weight=1)
    inner_frame.grid_columnconfigure(1, weight=2)


def show_problem_parameters(problem_name):
    global problem_para_entry_list
    global problem_para_value_type_list
    global problem_para_value_name_list
    clear_problem_param_frame()

    problem_param_frame['text'] = f"{problem_name}"

    if problem_name[-8:] == 'co_bench':
        yaml_file_path = f"../llm4ad/task/{objectives_var.get()}/co_bench/{problem_name}/paras.yaml"
    else:
        yaml_file_path = f"../llm4ad/task/{objectives_var.get()}/{problem_name}/paras.yaml"

    required_parameters, value_type, default_value = get_required_parameters(path=yaml_file_path)
    problem_para_value_type_list = value_type
    problem_para_value_name_list = required_parameters
    for i in range(len(required_parameters)):
        if i != 0:
            ttk.Label(problem_param_frame, text=required_parameters[i] + ':').grid(row=i - 1, column=0, sticky='nsew', padx=5, pady=10)
        problem_para_entry_list.append(ttk.Entry(problem_param_frame, width=10, bootstyle="warning"))
        if i != 0:
            problem_para_entry_list[-1].grid(row=i - 1, column=1, sticky='nsew', padx=5, pady=10)
            problem_param_frame.grid_rowconfigure(i - 1, weight=1)
        if default_value[i] is not None:
            problem_para_entry_list[-1].insert(0, str(default_value[i]))
    problem_param_frame.grid_columnconfigure(0, weight=1)
    problem_param_frame.grid_columnconfigure(1, weight=2)

    if len(required_parameters) < 5:
        for i in range(len(required_parameters), 5):
            problem_param_frame.grid_rowconfigure(i - 1, weight=1)


def get_required_parameters(path):
    required_parameters = []
    value_type = []
    default_value = []

    with open(path, 'r', encoding='utf-8') as file:
        data = yaml.safe_load(file)  # 使用 safe_load 读取 YAML 文件

    for key, value in data.items():
        required_parameters.append(key)
        value_type.append(str(type(value)))
        if value is None:
            default_value.append(value)
        else:
            default_value.append(str(value))

    return required_parameters, value_type, default_value


def clear_algo_param_frame():
    global method_para_entry_list
    global method_para_value_type_list
    global method_para_value_name_list
    method_para_value_type_list = []
    method_para_value_name_list = []
    method_para_entry_list = []
    for widget in algo_param_frame.winfo_children():
        widget.destroy()


def clear_problem_param_frame():
    global problem_para_entry_list
    global problem_para_value_type_list
    global problem_para_value_name_list
    problem_para_value_type_list = []
    problem_para_value_name_list = []
    problem_para_entry_list = []
    for widget in problem_param_frame.winfo_children():
        widget.destroy()


def problem_type_select(event=None):
    global problem_listbox
    global default_problem_index
    global objectives_var

    default_problem_index = None
    if problem_listbox is not None:
        problem_listbox.destroy()

    problem_listbox = tk.Listbox(problem_frame, height=6, bg='white', selectbackground='lightgray', font=('Comic Sans MS', 12))
    problem_listbox.pack(anchor=tk.NW, fill='both', expand=True, padx=5, pady=5)
    path = f'../llm4ad/task/{objectives_var.get()}'
    for name in os.listdir(path):
        full_path = os.path.join(path, name)
        if os.path.isdir(full_path) and name != '__pycache__' and name != '_data' and name != 'co_bench':
            problem_listbox.insert(tk.END, name)
        if name in default_problem:
            default_problem_index = problem_listbox.size() - 1

    if objectives_var.get() == 'optimization':
        path = f'../llm4ad/task/{objectives_var.get()}/co_bench'  # todo
        for name in os.listdir(path):
            full_path = os.path.join(path, name)
            if os.path.isdir(full_path) and name != '__pycache__' and name != '_data':
                problem_listbox.insert(tk.END, name)

    problem_listbox.bind("<<ListboxSelect>>", on_problem_select)
    on_problem_select(problem_listbox.select_set(default_problem_index))


###############################################################################

def on_plot_button_click():
    global process1
    global thread1
    global log_dir

    try:

        if not check_para():
            messagebox.showinfo("Warning", "Please configure the settings of LLM.")
            return

        llm_para, method_para, problem_para, profiler_para = return_para()

        init_fig(method_para['max_sample_nums'])

        process1 = multiprocessing.Process(target=main_gui, args=(llm_para, method_para, problem_para, profiler_para))
        process1.start()

        thread1 = threading.Thread(target=get_results, args=(profiler_para['log_dir'], method_para['max_sample_nums'],), daemon=True)
        thread1.start()

        log_dir = profiler_para['log_dir']

        plot_button['state'] = tk.DISABLED
        stop_button['state'] = tk.NORMAL
        # doc_button['state'] = tk.DISABLED
        doc_button['state'] = tk.NORMAL

    except ValueError:
        print("Invalid input. Please enter a number.")


def check_para():
    for i in llm_para_entry_list[1:]:
        if not get_entry_value(i):
            return False
    return True


def return_para():
    llm_para = {}
    method_para = {}
    problem_para = {}
    profiler_para = {}

    ####################

    for i in range(len(llm_para_entry_list)):
        llm_para[llm_para_value_name_list[i]] = get_entry_value(llm_para_entry_list[i])

    save_llm_config(llm_para)

    for i in range(len(method_para_entry_list)):
        method_para[method_para_value_name_list[i]] = method_para_entry_list[i].get()
        if method_para_value_type_list[i] == '<class \'int\'>':
            method_para[method_para_value_name_list[i]] = int(method_para_entry_list[i].get())

    method_para['num_samplers'] = method_para['num_evaluators']

    for i in range(len(problem_para_entry_list)):
        problem_para[problem_para_value_name_list[i]] = problem_para_entry_list[i].get()
        if problem_para_value_type_list[i] == '<class \'int\'>':
            problem_para[problem_para_value_name_list[i]] = int(problem_para_entry_list[i].get())

    ####################

    temp_str1 = problem_para['name']
    temp_str2 = method_para['name']
    profiler_para['name'] = get_profiler_name(temp_str2)
    process_start_time = datetime.now(pytz.timezone("Asia/Shanghai"))
    b = os.path.abspath('..')
    log_folder = b + '/GUI/logs/' + process_start_time.strftime(
        "%Y%m%d_%H%M%S") + f'_{temp_str1}' + f'_{temp_str2}'
    profiler_para['log_dir'] = log_folder
    profiler_para['archive_dir'] = b + '/GUI/topk_archive'
    profiler_para['archive_top_k'] = 32
    profiler_para['archive_seed_k'] = max(1, min(8, method_para.get('pop_size', 8)))

    ####################

    masked_llm_para = dict(llm_para)
    if masked_llm_para.get('key'):
        masked_llm_para['key'] = '***'
    print(masked_llm_para)
    print(method_para)
    print(problem_para)
    print(profiler_para)

    return llm_para, method_para, problem_para, profiler_para


def get_profiler_name(method_name):
    profiler_by_method = {
        'EoH': 'EoHProfiler',
        'ReEvo': 'ReEvoProfiler',
        'MCTS_AHD': 'MAProfiler',
        'HillClimb': 'HillClimbProfiler',
        'RandSample': 'RandSampleProfiler',
    }
    return profiler_by_method.get(method_name, 'ProfilerBase')

######################################################################

def init_fig(max_sample_nums):
    global stop_thread
    global have_stop_thread
    global thread1
    global process1
    global ax
    global figures
    global canvas

    stop_run()
    value_label.config(text=f"{0} samples")

    stop_thread = False
    have_stop_thread = False

    right_frame_label['text'] = 'Running'

    code_display.config(state='normal')
    code_display.delete(1.0, 'end')
    code_display.config(state='disabled')

    objective_label['text'] = 'Current best objective:'

    for widget in plot_frame.winfo_children():
        widget.destroy()

    font = {
        'family': 'Times New Roman',
        'size': 16
    }

    figures = plt.Figure(figsize=(4, 3), dpi=100)
    ax = figures.add_subplot(111)

    figures.patch.set_facecolor('white')
    ax.set_facecolor('white')

    ax.set_title(f"Result Display", fontdict=font)

    ax.plot()
    ax.set_xlim(left=0)
    ax.set_xlabel('Samples', fontdict=font)
    ax.set_ylabel('Current best objective', fontdict=font)
    ax.grid(True)

    if max_sample_nums <= 20:
        ax.set_xticks(np.arange(0, max_sample_nums + 1, 1))
    else:
        ticks = np.linspace(0, max_sample_nums, 11)
        ticks = np.round(ticks).astype(int)
        ax.set_xticks(ticks)

    canvas = FigureCanvasTkAgg(figures, master=plot_frame)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

# Queue for thread-safe GUI updates from polling thread to main thread
import queue
_gui_queue = queue.Queue()

def _process_gui_queue():
    if is_closing:
        return
    """Called periodically on the main thread to process pending GUI updates."""
    try:
        while True:
            action, args = _gui_queue.get_nowait()
            if action == 'update_display':
                index, log_dir, max_sample_nums = args
                try:
                    fig, alg, best_obj = plot_fig(index, log_dir, max_sample_nums)
                except Exception as exc:
                    print(f'Failed to read or plot sample {index}: {exc}', flush=True)
                    continue
                display_plot(index - 1)
                if alg is not None:
                    display_alg(alg)
                objective_label['text'] = f'Current best objective:{best_obj}'
            elif action == 'set_state':
                right_frame_label['text'] = args[0]
            elif action == 'show_error':
                messagebox.showerror("Error", "Except Error. Please check the terminal.")
                right_frame_label['text'] = 'Error'
            elif action == 'buttons_idle':
                plot_button['state'] = tk.NORMAL
                stop_button['state'] = tk.DISABLED
            elif action == 'stop_button_disabled':
                stop_button['state'] = tk.DISABLED
    except queue.Empty:
        pass
    if not is_closing:
        root.after(100, _process_gui_queue)


def get_results(log_dir, max_sample_nums):
    global figures
    global stop_thread
    global have_stop_thread
    index = 1

    while (not stop_thread) and (not check_finish(log_dir, index, max_sample_nums)) and (not except_error()):
        time.sleep(0.5)
        new = check(index, log_dir)
        if new:
            _gui_queue.put(('update_display', (index, log_dir, max_sample_nums)))
            index += 1

    if not stop_thread:
        _gui_queue.put(('set_state', ('Finished',)))

    if except_error():
        _gui_queue.put(('show_error', ()))

    have_stop_thread = True
    _gui_queue.put(('buttons_idle', ()))


def plot_fig(index, log_dir, max_sample_nums):
    global figures
    global ax
    ###############################################################
    generation = []
    best_value_list = []
    all_best_value = float('-inf')
    best_alg = None

    file_name_list = [log_dir + f'/samples/samples_{i * 200 + 1}~{(i + 1) * 200}.json' for i in range(((index - 1) // 200) + 1)]

    data = []
    for file_name in file_name_list:
        with open(file_name) as file:
            data.append(json.load(file))

    for i in range(index):
        individual = data[i // 200][((i+1) % 200)-1]
        code = individual['function']
        # alg = individual['algorithm']
        obj = individual['score']
        if obj is None:
            generation.append(i + 1)
            best_value_list.append(all_best_value)
            continue
        if obj > all_best_value:
            all_best_value = obj
            best_alg = code
        generation.append(i + 1)
        best_value_list.append(all_best_value)

    generation = np.array(generation)
    best_value_list = np.array(best_value_list)

    ###############################################################
    # plot

    font = {
        'family': 'Times New Roman',
        'size': 16
    }

    ax.clear()
    figures.patch.set_facecolor('white')
    ax.set_facecolor('white')

    ax.set_title(f"Result display", fontdict=font)

    # ax.plot(generation, best_value_list, color='tab:blue', marker='o')
    ax.plot(generation, best_value_list, color='tab:blue')
    ax.set_xlabel('Samples', fontdict=font)
    ax.set_ylabel('Current best objective', fontdict=font)
    ax.grid(True)

    if len(generation) <= max_sample_nums:
        if max_sample_nums<=20:
            ax.set_xticks(np.arange(0, max_sample_nums + 1, 1))
        else:
            ticks = np.linspace(0, max_sample_nums, 11)
            ticks = np.round(ticks).astype(int)
            ax.set_xticks(ticks)
    else:
        if len(generation)<=20:
            ax.set_xticks(np.arange(0, len(generation) + 1, 1))
        else:
            ticks = np.linspace(0, len(generation), 11)
            ticks = np.round(ticks).astype(int)
            ax.set_xticks(ticks)

    ###############################################################

    return figures, best_alg, all_best_value

def display_plot(index):
    global canvas
    canvas.draw()

    value_label.config(text=f"{index + 1} samples")

######################################################################

def display_alg(alg):
    code_display.config(state='normal')
    code_display.delete(1.0, 'end')
    code_display.insert(tk.END, alg)
    code_display.config(state='disabled')


def except_error():
    global process1
    try:
        if process1 is None:
            return False
        exitcode = process1.exitcode
        return exitcode is not None and exitcode != 0
    except Exception:
        return False


def check_finish(log_dir, index, max_sample_nums):
    return os.path.exists(log_dir + '/population/' + 'end.json') or index > max_sample_nums


def check(index, log_dir):
    temp_var1 = (index - 1) // 200
    return_value = False
    file_name = log_dir + f'/samples/samples_{temp_var1*200+1}~{(temp_var1+1)*200}.json'

    if os.path.exists(file_name):
        try:
            with open(file_name) as file:
                data = json.load(file)
        except (OSError, JSONDecodeError):
            return False
        if len(data) >= ((index-1) % 200)+1:
            return_value = True
    return return_value


def collect_descendant_processes(root_pid):
    try:
        root_process = psutil.Process(root_pid)
    except psutil.Error:
        return []

    try:
        descendants = root_process.children(recursive=True)
    except psutil.Error:
        return []
    return [proc for proc in descendants if proc.pid != os.getpid()]


def terminate_processes(processes, grace_seconds=2.0):
    unique_processes = []
    seen = set()
    for proc in processes:
        if proc.pid in seen or proc.pid == os.getpid():
            continue
        seen.add(proc.pid)
        unique_processes.append(proc)

    for proc in unique_processes:
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as exc:
            print(f'Failed to terminate process {proc.pid}: {exc}', flush=True)

    _, alive = psutil.wait_procs(unique_processes, timeout=grace_seconds)
    for proc in alive:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as exc:
            print(f'Failed to kill process {proc.pid}: {exc}', flush=True)

    if alive:
        psutil.wait_procs(alive, timeout=1.0)


def cleanup_child_processes():
    processes = collect_descendant_processes(os.getpid())
    if process1 is not None and process1.pid is not None:
        try:
            search_process = psutil.Process(process1.pid)
            processes.extend(search_process.children(recursive=True))
            processes.append(search_process)
        except psutil.Error:
            pass
    terminate_processes(processes)


def stop_run_thread():
    thread_stop = threading.Thread(target=stop_run, daemon=True)
    thread_stop.start()

def stop_run(wait_for_result_thread=True):
    global stop_thread
    global process1
    global thread1
    global have_stop_thread

    on_main = threading.current_thread() is threading.main_thread()

    # doc_button['state'] = tk.DISABLED
    if not is_closing:
        if on_main:
            stop_button['state'] = tk.DISABLED
        else:
            _gui_queue.put(('stop_button_disabled', ()))
    stop_thread = True
    cleanup_child_processes()
    deadline = time.time() + 5.0
    while (
        wait_for_result_thread
        and thread1 is not None
        and have_stop_thread is False
        and time.time() < deadline
    ):
        time.sleep(0.5)
        _ = 'stop'
    if not is_closing:
        if on_main:
            plot_button['state'] = tk.NORMAL
            stop_button['state'] = tk.DISABLED
        else:
            _gui_queue.put(('buttons_idle', ()))
    process1 = None
    thread1 = None


def exit_run(exit_code=0):
    global is_closing
    global event_loop_running
    global exit_status
    is_closing = True
    exit_status = exit_code
    stop_run(wait_for_result_thread=False)
    try:
        root.destroy()
    except tk.TclError:
        pass
    event_loop_running = False


def handle_exit_signal(signum, frame):
    global pending_exit_code
    pending_exit_code = 128 + signum


def restore_stdin():
    if stdin_fd is not None and stdin_termios is not None:
        try:
            termios.tcsetattr(stdin_fd, termios.TCSADRAIN, stdin_termios)
        except termios.error:
            pass


def start_terminal_interrupt_watcher():
    global stdin_fd
    global stdin_termios

    if not sys.stdin.isatty():
        signal.signal(signal.SIGINT, handle_exit_signal)
        signal.signal(signal.SIGTERM, handle_exit_signal)
        return

    stdin_fd = sys.stdin.fileno()
    stdin_termios = termios.tcgetattr(stdin_fd)
    new_termios = list(stdin_termios)
    new_termios[3] &= ~(termios.ICANON | termios.ECHO | termios.ISIG)
    new_termios[6][termios.VMIN] = 1
    new_termios[6][termios.VTIME] = 0
    termios.tcsetattr(stdin_fd, termios.TCSADRAIN, new_termios)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, handle_exit_signal)

    def wait_for_ctrl_c():
        while True:
            try:
                char = os.read(stdin_fd, 1)
            except OSError:
                return
            if char == b'\x03':
                handle_exit_signal(signal.SIGINT, None)
                return

    signal_thread = threading.Thread(target=wait_for_ctrl_c, daemon=True)
    signal_thread.start()


def poll_exit_signal():
    if pending_exit_code is not None:
        exit_run(pending_exit_code)
        return
    if is_closing:
        return
    if not is_closing:
        root.after(100, poll_exit_signal)


def run_tk_event_loop():
    global event_loop_running
    try:
        while event_loop_running:
            root.update()
            time.sleep(0.05)
    except tk.TclError:
        pass
    return exit_status


atexit.register(cleanup_child_processes)
atexit.register(restore_stdin)
start_terminal_interrupt_watcher()


###############################################################################

if __name__ == '__main__':

    root = ttk.Window()
    root.title("LLM4AD")
    root.geometry("1500x900")
    root.protocol("WM_DELETE_WINDOW", exit_run)

    root.iconbitmap('./image/icon.ico')

    style = tkttk.Style()
    style.configure("TLabelframe.Label", font=('Helvetica', 15))
    style.configure("TLabel", font=('Comic Sans MS', 12))
    style.configure("TCombobox", font=('Comic Sans MS', 10))

    photo_doc = tk.PhotoImage(file=r"./image/document.png")
    photoimage_doc = photo_doc.subsample(10, 10)
    photo_web = tk.PhotoImage(file=r"./image/website.png")
    photoimage_web = photo_web.subsample(10, 10)
    photo_git = tk.PhotoImage(file=r"./image/github.png")
    photoimage_git = photo_git.subsample(10, 10)
    photo_qq = tk.PhotoImage(file=r"./image/qq.png")
    photoimage_qq = photo_qq.subsample(10, 10)

    top_frame = ttk.Frame(root, height=30, bootstyle="info")
    top_frame.pack(fill='x')
    link_doc = ttk.Button(top_frame, image=photoimage_doc, command=open_doc_link, bootstyle="info")
    link_doc.pack(side=tk.LEFT, padx=3)
    link_git = ttk.Button(top_frame, image=photoimage_git, command=open_github_link, bootstyle="info")
    link_git.pack(side=tk.LEFT, padx=3)
    link_web = ttk.Button(top_frame, image=photoimage_web, command=open_website_link, bootstyle="info")
    link_web.pack(side=tk.LEFT, padx=3)
    link_qq = ttk.Button(top_frame, image=photoimage_qq, command=open_qq_link, bootstyle="info")
    link_qq.pack(side=tk.LEFT, padx=3)

    bottom_frame = ttk.Frame(root)
    bottom_frame.pack(fill='both', expand=True)
    left_frame = ttk.Frame(bottom_frame)
    left_frame.grid(row=0, column=0, sticky="nsew")
    ttk.Separator(bottom_frame, orient='vertical', bootstyle="secondary").grid(row=0, column=1, sticky="ns")
    right_frame = ttk.Frame(bottom_frame)
    right_frame.grid(row=0, column=2, sticky="nsew")

    bottom_frame.grid_rowconfigure(0, weight=1)
    bottom_frame.grid_columnconfigure(0, weight=2)
    bottom_frame.grid_columnconfigure(1, weight=1)
    bottom_frame.grid_columnconfigure(2, weight=30)

    #####################################################

    llm_frame = ttk.Labelframe(left_frame, text="LLM setups", bootstyle="dark")
    llm_frame.pack(anchor=tk.NW, fill=tk.X, padx=5, pady=5)

    for i in range(len(llm_para_value_name_list)):
        llm_para_entry_list.append(PlaceholderEntry(llm_frame, width=70, bootstyle="dark", placeholder=llm_para_placeholder_list[i]))
        if i != 0:
            ttk.Label(llm_frame, text=llm_para_value_name_list[i] + ':').grid(row=i - 1, column=0, sticky='ns', padx=5, pady=5)
            llm_para_entry_list[-1].grid(row=i - 1, column=1, sticky='ns', padx=5, pady=5)
            llm_frame.grid_rowconfigure(i - 1, weight=1)

    llm_frame.grid_columnconfigure(0, weight=1)
    llm_frame.grid_columnconfigure(1, weight=1)

    with_default_parameter = False
    if with_default_parameter:
        for i in range(len(llm_para_value_name_list)):
            set_entry_value(llm_para_entry_list[i], llm_para_default_value_list[i])
    else:
        set_entry_value(llm_para_entry_list[0], llm_para_default_value_list[0])

    saved_llm_config = load_llm_config()
    for i, name in enumerate(llm_para_value_name_list):
        if saved_llm_config.get(name):
            set_entry_value(llm_para_entry_list[i], saved_llm_config[name])

    ############

    container_frame_1 = tk.Frame(left_frame)
    container_frame_1.pack(fill=tk.BOTH, expand=True)

    algo_frame = ttk.Labelframe(container_frame_1, text="Methods", bootstyle="primary")
    algo_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
    problem_frame = ttk.Labelframe(container_frame_1, text="Tasks", bootstyle="warning")
    problem_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

    ############

    container_frame_2 = tk.Frame(left_frame)
    container_frame_2.pack(fill=tk.BOTH, expand=True)

    algo_param_frame = ttk.Labelframe(container_frame_2, text="eoh", bootstyle="primary")
    algo_param_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
    problem_param_frame = ttk.Labelframe(container_frame_2, text="admissible_set", bootstyle="warning")
    problem_param_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

    ############

    algo_listbox = tk.Listbox(algo_frame, height=6, bg='white', selectbackground='lightgray', font=('Comic Sans MS', 12))
    algo_listbox.pack(anchor=tk.NW, fill='both', expand=True, padx=5, pady=5)
    default_method_index = None
    path = '../llm4ad/method'
    for name in os.listdir(path):
        full_path = os.path.join(path, name)
        if os.path.isdir(full_path) and name != '__pycache__':
            algo_listbox.insert(tk.END, name)
        if name == default_method:
            default_method_index = algo_listbox.size() - 1

    algo_listbox.bind("<<ListboxSelect>>", on_algo_select)
    on_algo_select(algo_listbox.select_set(default_method_index))

    ############

    objectives_var = tk.StringVar(value="optimization")
    objectives_frame = tk.Frame(problem_frame, bg='white')
    objectives_frame.pack(anchor=tk.NW, pady=5)
    radiobutton_list = []
    for _, dict_name, _ in os.walk('../llm4ad/task'):
        for name in dict_name:
            if name != '__pycache__' and name != '_data':
                radiobutton_list.append(name)
        break
    combobox = ttk.Combobox(objectives_frame, state='readonly', values=radiobutton_list, textvariable=objectives_var, bootstyle="warning", font=('Comic Sans MS', 12))
    combobox.bind('<<ComboboxSelected>>', problem_type_select)
    combobox.pack(anchor=tk.NW, padx=5, pady=5)
    problem_type_select()

    ############

    plot_button = ttk.Button(left_frame, text="Run", command=on_plot_button_click, width=12, bootstyle="primary-outline", state=tk.NORMAL)
    plot_button.pack(side='left', pady=20, expand=True)

    stop_button = ttk.Button(left_frame, text="Stop", command=stop_run_thread, width=12, bootstyle="warning-outline", state=tk.DISABLED)
    stop_button.pack(side='left', pady=20, expand=True)

    doc_button = ttk.Button(left_frame, text="Log files", command=open_folder, width=12, bootstyle="dark-outline", state=tk.DISABLED)
    doc_button.pack(side='left', pady=20, expand=True)

    ##########################################################

    state_frame = ttk.Frame(right_frame)
    state_frame.grid(row=0, column=0, sticky='ns', padx=5, pady=5)
    code_frame = ttk.Frame(right_frame)
    code_frame.grid(row=0, column=1, sticky='ns', padx=5, pady=5)

    plot_frame = tk.Frame(right_frame, bg='white')
    plot_frame.grid(row=1, column=0, columnspan=2, sticky='nsew', padx=5, pady=5)

    right_frame.grid_rowconfigure(0, weight=400)
    right_frame.grid_rowconfigure(1, weight=2500)
    right_frame.grid_columnconfigure(0, weight=500)
    right_frame.grid_columnconfigure(1, weight=500)

    ###

    right_frame_label = ttk.Label(state_frame, text="Wait", anchor='w')
    right_frame_label.pack(fill=tk.X, padx=10, pady=10)

    value_label = ttk.Label(state_frame, text="0 samples", anchor='w')
    value_label.pack(fill=tk.X, padx=10, pady=10)

    objective_label = ttk.Label(state_frame, text="Current best objective:", anchor='w')
    objective_label.pack(fill=tk.X, padx=10, pady=10)

    ###

    code_display_frame = ttk.Labelframe(code_frame, text="Current best algorithm:", bootstyle="dark")
    code_display_frame.pack(anchor=tk.NW, fill=tk.X, padx=5, pady=5)
    code_display = tk.Text(code_display_frame, height=14, width=55)
    code_display.pack(fill='both', expand=True, padx=5, pady=5)
    sorting_algorithm = ""
    code_display.insert(tk.END, sorting_algorithm)
    code_display.config(state='disabled')

    ##########################################################

    # Start the main-thread queue processor before entering the event loop
    root.after(100, _process_gui_queue)
    root.after(100, poll_exit_signal)
    sys.exit(run_tk_event_loop())

    ##########################################################
