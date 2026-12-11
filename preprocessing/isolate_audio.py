'''
import huggingface_hub

huggingface_hub.snapshot_download (
    repo_id="pyannote/speaker-diarization-community-1",               --> used to get initial bits
    local_dir="./preprocessing/pyannote"
)
'''

#https://github.com/pyannote/pyannote-audio

import os



def extract_participant_timestamps (wav_path):
    #only needs to run at spontaneous dialogue (as interviewer will repond)
    #we only want the audio for when the patient is speaking, so we take out other speakers by keeping track of the timestamps assigned to each speaker

    ffmpeg = r"C:\ffmpeg\bin"

    active = os.add_dll_directory(ffmpeg)  #pyannote requires ffmpeg's dll; also has to assigned to a variable to keep it running
    
    import torch  #doesnt work in the py file, has to be initialized after ffmpeg added?
    from pyannote.audio import Pipeline
    from pyannote.audio.pipelines.utils.hook import ProgressHook

    print (os.getcwd())
    
    pipeline = Pipeline.from_pretrained("../../preprocessing/pyannote")
    pipeline.to(torch.device("cuda"))

    with ProgressHook() as hook:
        output = pipeline(wav_path, hook=hook)

    #for turn, speaker in output.speaker_diarization:
    #    print(f"start={turn.start:.1f}s stop={turn.end:.1f}s speaker_{speaker}")  #boiler plate from pyannote github

    #assumption: participant spoke longer than interviewer; 2d array of start and turn 
    speaker_1 = []
    speaker_2 = []
    speaker_3 = [] #some audio includes a helper of the participant

    for turn, speaker in output.speaker_diarization:    #just get timestamps
        if speaker == "SPEAKER_00":
            speaker_1.append ([round(turn.start, 2), round (turn.end, 2)])
        elif speaker == "SPEAKER_01":
            speaker_2.append ([round(turn.start, 2), round (turn.end, 2)])
        else:
            speaker_3.append ([round(turn.start, 2), round (turn.end, 2)])

    print (speaker_1)
    print (speaker_2)
    print (speaker_3)

    #get differences and sum
    time_speaking = [0, 0, 0] #record time spoken here
    speaker_index = 0 #which speaker
    for speaker in [speaker_1, speaker_2, speaker_3]:
        for time_stamp in speaker:
            #print (time_speaking[speaker_index])
            time_speaking[speaker_index] += (time_stamp[1] - time_stamp[0]) #add the difference between the start and end times
            #print (time_stamp[0])
            #print (time_stamp[1])
            #print (time_stamp[1] - time_stamp[0])
            #print (time_speaking[speaker_index])
        speaker_index += 1 #next speaker
    print (time_speaking)

    #return correct time stamps (max speaking time)
    if max (time_speaking) == time_speaking[0]:
        #print (speaker_1)
        return (speaker_1)
    elif max (time_speaking) == time_speaking[1]:
        return (speaker_2)
    else:
        return (speaker_3)  #should not occur




#extract_participant_timestamps ("./preprocessing/test.wav")