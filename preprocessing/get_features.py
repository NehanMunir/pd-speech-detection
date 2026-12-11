import subprocess, os  #https://www.fon.hum.uva.nl/praat/manual/Scripting_6_9__Calling_from_the_command_line.html
#& "C:\Program Files\Praat.exe"


def main(patients):

    parent_directory = os.getcwd() 
    praat_directory = r"C:\Program Files\Praat.exe"  #choose your own
    print("Current Directory:", parent_directory)  #should be base repo dir 
    script_file = r""+os.getcwd()+"/preprocessing/analysis.praat" #praat script saved in preprocessing

    for patient in patients:
        #add features in a seperate function

        #create SD and Rt dicts for each patient and stuff them with 10 sec wav file features
        patients[patient]["SD"] = {}
        patients[patient]["RT"] = {}

        #create link to wav file being processed  (goal: get a dict in the dict containing features)
        for i in range (patients[patient]["rt_splits"]):
            wav_file = r""+patients[patient]["rt_split_link"]+"/"+str(i)+".wav"
            arr_features = add_praat_features (praat_directory, script_file, wav_file)
            patients[patient]["RT"][i] = arr_features
            

        for i in range (patients[patient]["sd_splits"]):
            wav_file = r""+patients[patient]["sd_split_link"]+"/"+str(i)+".wav"
            arr_features = add_praat_features (praat_directory, script_file, wav_file)
            patients[patient]["SD"][i] = arr_features

        print ("Final feature list for patient "+str(patient)+" is: "+str(patients[patient]))


    return patients





def add_praat_features (praat_directory, script_file, wav_file):
    res = subprocess.run([praat_directory, "--run", script_file, wav_file], capture_output=True, text=True)
    #create dict
    feature_dict = {}
    print (res.stdout) #We have to split it based on features
    feature_list = res.stdout.replace("\x00", "").splitlines()  #invalid literal for int() with base 10: '4\x00.\x006\x001\x008\x003\x003\x002\x009\x005\x003\x002\x004\x005\x007\x009\x001\x00'; could not convert string to float: ''
    print (feature_list)
    while "" in feature_list:
        feature_list.remove("")
    print (feature_list)
    feature_counter = 0
    for feature in ["CPPS","HNR","Shimmer (local)", "Shimmer (local_dB)", "LTAS Slope", "LTAS Tilt", "Median Pitch", "Mean Pitch", "Standard Deviation", 
                    "Minimum Pitch", "Maximum Pitch", "Number of Pulses", "Number of Periods", "Mean Period", "Standard Deviation of Period", 
                    "Fraction of Locally Unvoiced Frames", "Number of Voice Breaks", "Degree of Voice Breaks", "Jitter (local)", "Jitter (local, absolute)",
                    "Jitter (rap)", "Jitter (ppq5)", "Jitter (ddp)", "Shimmer (apq3)", "Shimmer (apq5)", "Shimmer (apq11)", "Shimmer (dda)",
                    "Mean autocorrelation", "Mean noise-to-harmonics ratio", "Mean of the Points", "Mean of the Curve", "Formant-1 Mean", "Formant-2 Mean",
                    "Formant-3 Mean", "Formant-1 Standard Deviation", "Formant-2 Standard Deviation", "Formant-3 Standard Deviation", "Minimum Intensity",
                    "Maximum Intensity", "Range of Intensity", "Mean Intensity", "Intensity Standard Deviation"]:
        if feature_list[feature_counter] != "--undefined--":
            feature_val = float(feature_list[feature_counter])
            feature_dict[feature] = feature_val
        else: #we want the csv and pd to detect that it is NaN
            feature_val = None
            feature_dict[feature] = feature_val

        feature_counter += 1
    print (feature_dict)
    return feature_dict    






