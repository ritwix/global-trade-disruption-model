import matplotlib.pyplot as plt
from pdb import set_trace
import seaborn as sns
from glob import glob
import pandas as pd


from collections import deque

def read_lines_with_context(filename="your_file.txt"):
    """
    Reads a file line by line and prints the current line, plus the two
    lines immediately preceding it, whenever the current line contains
    "Result-> Feasible".
    """
    # Initialize a deque to store the preceding lines.
    # maxlen=2 ensures it only keeps the last two lines.
    previous_lines = deque(maxlen=2)
    target_string = "Result-> Feasible"
    found_blocks = []

    try:
        with open(filename, 'r') as file:
            for current_line in file:
                # Check if the current line contains the target string
                if target_string in current_line:
                    # The context is the two lines stored in the deque
                    context_lines = list(previous_lines)
                    
                    # The complete block is the two preceding lines + the current line
                    block = context_lines + [current_line]
                    found_blocks.append(block)
                
                # After checking, add the current line to the deque for the next iteration
                previous_lines.append(current_line)
        
        return found_blocks

    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found.")
        return []

def plot_obj_slack(data):

    RC_PARAMS = {
            'text.usetex': True,
            'font.family': 'serif',
            # 'font.serif': 'Times New Roman',
            'legend.frameon': False,
            'xtick.labelsize': 20,
            'ytick.labelsize': 20,
            'axes.labelsize': 20,
            'legend.fontsize':20,
            'axes.titlesize':20
            }
    sns.set_theme(style="whitegrid", rc=RC_PARAMS)
    plt.figure(figsize=(10,8))
    ax = sns.lineplot(x="slack", y="obj", hue="delta", data=data, marker='o')
    ax.set_xscale('log')
    plt.savefig("../plots/osd_d0.15_obj_vs_slack.pdf") 

def main():

    obj_slack_df_list = []
    filelist = glob("../logs/lp_io_disruption_t0.01_d0.??_2025*.log") + glob("../logs/lp_io_disruption_t0.01_d0.?_2025*.log")
    for logfile in filelist:
        obj_slack_dict = {
            "iter": [],
            "obj": [],
            "slack": []
        }
        delta = float(logfile.split("/")[-1].split("_")[4][1:])
        found_blocks = read_lines_with_context(filename=logfile)
        for block in found_blocks:
            obj_val = float(block[0].split()[-1])
            iter_no = int(block[2].split()[4][:-1])
            slack_val= float(block[2].split()[5].split("=")[-1])
            obj_slack_dict["iter"].append(iter_no)
            obj_slack_dict["obj"].append(obj_val)
            obj_slack_dict["slack"].append(slack_val)
        obj_slack_df = pd.DataFrame(obj_slack_dict)
        obj_slack_df["delta"] = delta
        obj_slack_df_list.append(obj_slack_df)
    
    obj_slack_combined_df = pd.concat(obj_slack_df_list, axis=0)
    plt.figure(figsize=(8,8))
    set_trace()
    plot_obj_slack(obj_slack_combined_df)
        
        
        
    
if __name__ == "__main__":
    main()            
            
    


