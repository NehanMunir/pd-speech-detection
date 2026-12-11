#done with help from previous works of James A. Curtis, PhD, CCC-SLP, BCS-S:  https://www.jamescurtisphd.me/

# Looking for: Smoothed Cepstral Peak Prominence (CPPS), Harmonics-to-noise Ratio (HNR), Shimmer Local, Shimmer Local dB, and Slope of LTAS
#How to use Praat to get these values:

#CPPS: Analyze periodicity -- PowerCepstrogram -- To PowerCepstrogram… -- Query -- Get CPPS

#HNR: Analyze periodicity -- To Pitch (cc); Sound + Pitch -- Analyze periodicity -- To PointProcess (cc); Sound + Pitch + PointProcess -- Query -- Voice report (SO MUCH INFO)

#Shimmer Local: Analyze periodicity -- To PointProcess (periodic, cc); Sound + PointProcess -- Query -- Get Shimmer (both local and localDb)

#LTAS slope: Analyze spectrum -- Get LTAS -- Query -- Get Slope; also wanted tilt (not sure how to do that)


#create param for sound file
form Test
    sentence file
endform

Read from file: file$

#https://www.fon.hum.uva.nl/praat/manual/Scripting_4_3__Querying_objects.html, https://www.fon.hum.uva.nl/praat/manual/Scripting_6_1__Arguments_to_the_script.html

Rename... audio

#CPPS
select Sound audio
#check if we need filter on this
#https://www.fon.hum.uva.nl/praat/manual/Sound__To_Sound__blind_source_separation____.html check out voice seperation if we have time or model is wrong a lot
To PowerCepstrogram... 60 0.002 5000 50
cpps = Get CPPS... yes 0.02 0.0005 60 330 0.05 Parabolic 0.001 0.05 Straight Robust slow



#HNR
select Sound audio
To Pitch (cc)... 0 75 15 no 0.03 0.45 0.01 0.35 0.14 600
Rename... pitch_file
select Sound audio
plus Pitch pitch_file
To PointProcess (cc)
Rename... pp_file
select Sound audio
plus Pitch pitch_file
plus PointProcess pp_file
cs_report$ = Voice report... 0 0 75 600 1.3 1.6 0.03 0.45 

#So much info! Example text in preprocessing --> pasted below!
#Pitch:
#   Median pitch: 122.265 Hz
#   Mean pitch: 126.325 Hz
#  Standard deviation: 14.205 Hz
#   Minimum pitch: 97.648 Hz
#   Maximum pitch: 178.621 Hz
#Pulses:
#   Number of pulses: 627
#  Number of periods: 600
#   Mean period: 7.941307E-3 seconds
#   Standard deviation of period: 0.862605E-3 seconds
#Voicing:
#   Fraction of locally unvoiced frames: 48.529%   (1452 / 2992)
#   Number of voice breaks: 26
#   Degree of voice breaks: 52.187%   (5.218718 seconds / 10.000000 seconds)
#Jitter:
#   Jitter (local): 2.293%
#   Jitter (local, absolute): 182.071E-6 seconds
#   Jitter (rap): 0.761%
#   Jitter (ppq5): 0.955%
#   Jitter (ddp): 2.282%
#Shimmer:
#   Shimmer (local): 10.990%
#   Shimmer (local, dB): 1.049 dB
#   Shimmer (apq3): 3.860%
#  Shimmer (apq5): 5.488%
#   Shimmer (apq11): 9.585%
#   Shimmer (dda): 11.580%
#Harmonicity of the voiced parts only:
#   Mean autocorrelation: 0.921616
#   Mean noise-to-harmonics ratio: 0.100927
#   Mean harmonics-to-noise ratio: 13.309 dB
#H1-minus-H2:
#   Mean of the points: 4.810 dB
#   Mean of the curve: 8.260 dB

if index(cs_report$, "Mean harmonics-to-noise ratio: ") > 0
    mean_hnr = extractNumber (cs_report$, "Mean harmonics-to-noise ratio: ")
else
    mean_hnr = undefined
endif

if index(cs_report$, "Median pitch: ") > 0
    median_pitch = extractNumber (cs_report$, "Median pitch: ")
else
    median_pitch = undefined
endif

if index(cs_report$, "Mean pitch: ") > 0
    mean_pitch = extractNumber (cs_report$, "Mean pitch: ")
else
    mean_pitch = undefined
endif

if index(cs_report$, "Standard deviation: ") > 0
    std_dev = extractNumber (cs_report$, "Standard deviation: ")
else
    std_dev = undefined
endif

if index(cs_report$, "Minimum pitch: ") > 0
    min_pitch = extractNumber (cs_report$, "Minimum pitch: ")
else
    min_pitch = undefined
endif

if index(cs_report$, "Maximum pitch: ") > 0
    max_pitch = extractNumber (cs_report$, "Maximum pitch: ")
else
    meax_pitch = undefined
endif

if index(cs_report$, "Number of pulses: ") > 0
    num_pulse = extractNumber (cs_report$, "Number of pulses: ")
else
    num_pulse = undefined
endif

if index(cs_report$, "Number of periods: ") > 0
    num_period = extractNumber (cs_report$, "Number of periods: ")
else
    num_period = undefined
endif

if index(cs_report$, "Mean period: ") > 0
    mean_period = extractNumber (cs_report$, "Mean period: ")
else
    mean_period = undefined
endif

if index(cs_report$, "Standard deviation of period: ") > 0
    std_period = extractNumber (cs_report$, "Standard deviation of period: ")
else
    std_period = undefined
endif

if index(cs_report$, "Fraction of locally unvoiced frames: ") > 0
    frac_frames = extractNumber (cs_report$, "Fraction of locally unvoiced frames: ")
else
    frac_frames = undefined
endif

if index(cs_report$, "Number of voice breaks: ") > 0
    num_breaks = extractNumber (cs_report$, "Number of voice breaks: ")
else
    num_breaks = undefined
endif

if index(cs_report$, "Degree of voice breaks: ") > 0
    deg_breaks = extractNumber (cs_report$, "Degree of voice breaks: ")
else
    deg_breaks = undefined
endif

if index(cs_report$, "Jitter (local) ") > 0
    jitter_loc = extractNumber (cs_report$, "Jitter (local): ")
else
    jitter_loc = undefined
endif

if index(cs_report$, "Jitter (local, absolute): ") > 0
    jitter_loc_abs = extractNumber (cs_report$, "Jitter (local, absolute): ")
else
    jitter_loc_abs = undefined
endif

if index(cs_report$, "Jitter (rap): ") > 0
    jitter_rap = extractNumber (cs_report$, "Jitter (rap): ")
else
    jitter_rap = undefined
endif

if index(cs_report$, "Jitter (ppq5): ") > 0
    jitter_5 = extractNumber (cs_report$, "Jitter (ppq5): ")
else
    jitter_5 = undefined
endif

if index(cs_report$, "Jitter (ddp): ") > 0
    jitter_ddp = extractNumber (cs_report$, "Jitter (ddp): ")
else
    jitter_ddp = undefined
endif

if index(cs_report$, "Shimmer (apq3): ") > 0
    shimmer_3 = extractNumber (cs_report$, "Shimmer (apq3): ")
else
    shimmer_3 = undefined
endif

if index(cs_report$, "Shimmer (apq5): ") > 0
    shimmer_5 = extractNumber (cs_report$, "Shimmer (apq5): ")
else
    shimmer_5 = undefined
endif

if index(cs_report$, "Shimmer (apq11): ") > 0
    shimmer_11 = extractNumber (cs_report$, "Shimmer (apq11): ")
else
    shimmer_11 = undefined
endif

if index(cs_report$, "Shimmer (dda): ") > 0
    shimmer_dda = extractNumber (cs_report$, "Shimmer (dda): ")
else
    shimmer_dda = undefined
endif

if index(cs_report$, "Mean autocorrelation: ") > 0
    mean_auto = extractNumber (cs_report$, "Mean autocorrelation: ")
else
    mean_auto = undefined
endif

if index(cs_report$, "Mean noise-to-harmonics ratio: ") > 0
    mean_nhr = extractNumber (cs_report$, "Mean noise-to-harmonics ratio: ")
else
    mean_nhr = undefined
endif

if index(cs_report$, "Mean of the points: ") > 0
    mean_points = extractNumber (cs_report$, "Mean of the points: ")
else
    mean_points = undefined
endif

if index(cs_report$, "Mean of the curve: ") > 0
    mean_curve = extractNumber (cs_report$, "Mean of the curve: ")
else
    mean_curve = undefined
endif



#Shimmer
select Sound audio
To PointProcess (periodic, cc)... 75 600
Rename... pp_file
select Sound audio
plus PointProcess pp_file
shimmer_p = Get shimmer (local)... 0 0 0.0001 0.02 1.3 1.6
#mult by 100
shimmer_localdB = Get shimmer (local_dB)... 0 0 0.0001 0.02 1.3 1.6



# LTAS Slope
select Sound audio
To Ltas... 1
Rename... avg_spec
ltas_m = Get slope... 0 1000 1000 4000 energy
select Ltas avg_spec
Compute trend line... 600 4000
ltas_t = Get slope... 0 1000 1000 4000 energy
#this gives tilt

#formant https://praat.org/manual/Sound__To_Formant__burg____.html
select Sound audio
To Formant (burg)... 0 5 5500 0.025 50
f1_mean = Get mean... 1 0 0 Hertz
f2_mean = Get mean... 2 0 0 Hertz
f3_mean = Get mean... 3 0 0 Hertz
f1_std = Get standard deviation... 1 0 0 Hertz
f2_std = Get standard deviation... 2 0 0 Hertz
f3_std = Get standard deviation... 3 0 0 Hertz

#intensity
select Sound audio
To Intensity... 100 0 "yes"
min_intensity = Get minimum... 0 0 Parabolic
max_intensity = Get maximum... 0 0 Parabolic
range_intensity = max_intensity - min_intensity
mean_intensity = Get mean... 0 0 Energy
std_intensity = Get standard deviation... 0 0





#writeInfoLine: "CPPS: " + string$(cpps)
#appendInfoLine: ""
#appendInfoLine: "HNR: " + string$(mean_hnr)
#appendInfoLine: ""
#appendInfoLine: "Shimmer (local): " + string$(shimmer_p)
#appendInfoLine: ""
#appendInfoLine: "Shimmer (local_dB): " + string$(shimmer_localdB)
#appendInfoLine: ""
#appendInfoLine: "LTAS Slope: " + string$(ltas_m)
#appendInfoLine: ""
#appendInfoLine: "LTAS Tilt: " + string$(ltas_t)

writeInfoLine: string$(cpps)
appendInfoLine: string$(mean_hnr)
appendInfoLine: string$(shimmer_p)
appendInfoLine: string$(shimmer_localdB)
appendInfoLine: string$(ltas_m)
appendInfoLine: string$(ltas_t)

appendInfoLine: string$(median_pitch)
appendInfoLine: string$(mean_pitch)
appendInfoLine: string$(std_dev)
appendInfoLine: string$(min_pitch)
appendInfoLine: string$(max_pitch)

appendInfoLine: string$(num_pulse)
appendInfoLine: string$(num_period)
appendInfoLine: string$(mean_period)
appendInfoLine: string$(std_period)
appendInfoLine: string$(frac_frames)


appendInfoLine: string$(num_breaks)
appendInfoLine: string$(deg_breaks)
appendInfoLine: string$(jitter_loc)
appendInfoLine: string$(jitter_loc_abs)
appendInfoLine: string$(jitter_rap)

appendInfoLine: string$(jitter_5)
appendInfoLine: string$(jitter_ddp)
appendInfoLine: string$(shimmer_3)
appendInfoLine: string$(shimmer_5)
appendInfoLine: string$(shimmer_11)

appendInfoLine: string$(shimmer_dda)
appendInfoLine: string$(mean_auto)
appendInfoLine: string$(mean_nhr)
appendInfoLine: string$(mean_points)
appendInfoLine: string$(mean_curve)

appendInfoLine: string$(f1_mean)
appendInfoLine: string$(f2_mean)
appendInfoLine: string$(f3_mean)
appendInfoLine: string$(f1_std)
appendInfoLine: string$(f2_std)
appendInfoLine: string$(f3_std)

appendInfoLine: string$(min_intensity)
appendInfoLine: string$(max_intensity)
appendInfoLine: string$(range_intensity)
appendInfoLine: string$(mean_intensity)
appendInfoLine: string$(std_intensity)