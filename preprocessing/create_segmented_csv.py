import csv

def create_csv (patients, dir_link):

    #https://docs.python.org/3/library/csv.html
    features = ["CPPS","HNR","Shimmer (local)", "Shimmer (local_dB)", "LTAS Slope", "LTAS Tilt", "Median Pitch", "Mean Pitch", "Standard Deviation", 
                "Minimum Pitch", "Maximum Pitch", "Number of Pulses", "Number of Periods", "Mean Period", "Standard Deviation of Period", 
                "Fraction of Locally Unvoiced Frames", "Number of Voice Breaks", "Degree of Voice Breaks", "Jitter (local)", "Jitter (local, absolute)",
                "Jitter (rap)", "Jitter (ppq5)", "Jitter (ddp)", "Shimmer (apq3)", "Shimmer (apq5)", "Shimmer (apq11)", "Shimmer (dda)",
                "Mean autocorrelation", "Mean noise-to-harmonics ratio", "Mean of the Points", "Mean of the Curve", "Formant-1 Mean", "Formant-2 Mean",
                "Formant-3 Mean", "Formant-1 Standard Deviation", "Formant-2 Standard Deviation", "Formant-3 Standard Deviation", "Minimum Intensity",
                "Maximum Intensity", "Range of Intensity", "Mean Intensity", "Intensity Standard Deviation"]


    with open (dir_link, "w", newline='') as csvfile:
        writer = csv.writer(csvfile)
        labels = ["participant_id", "task", "segment_id", "PD"] #label like the csv for progress report
        labels.extend (features)
        writer.writerow (labels)

        for patient in patients.keys():
            #want to iterate over segments patients[patient]["RT"][i] = arr_features
            for segment in patients[patient]["RT"].keys():
                row_vals = [patient, "RT", segment, int(patients[patient]["PD"])]
                for feature in features:
                    row_vals.append (patients[patient]["RT"][segment][feature])
                writer.writerow (row_vals)    

            for segment in patients[patient]["SD"].keys():
                row_vals = [patient, "SD", segment, int(patients[patient]["PD"])]
                for feature in features:
                    row_vals.append (patients[patient]["SD"][segment][feature])
                writer.writerow (row_vals) 

