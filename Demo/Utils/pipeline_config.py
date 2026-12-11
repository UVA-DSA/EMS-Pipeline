# -- Pipeline option configuration -- 
datacollection = True
videostream = True
audiostream = True
smartwatchStream = True
conceptExtractionStream = True
protocolStream = True
interventionStream = True
transcriptStream = True

# ------------------- Speech to Text Control ------------------- #
# speech_model = 'conformer' 
speech_model = 'whisper'

# -- EMS Conformer configuration ------
# conformer_model_type = 'all_14_model.tflite' # for tflite
# conformer_model_type = 'finetuned-conformer.tflite' # for finetuned tflite
conformer_model_type = 'h5'  # for base model

# -- EMS Agent configuration ------
# Which protocol predictor the pipeline runs:
#   'claude'   - Claude API (EMS_Agent/claude_protocol_predictor.py); needs ANTHROPIC_API_KEY
#   'tinybert' - local EMSTinyBERT model (settings below)
protocol_backend = 'claude'

# Claude settings (used when protocol_backend == 'claude')
claude_protocol_model = 'claude-opus-5'  # thinking is turned off for latency; Opus 5.5 cannot turn it off
claude_protocol_effort = 'low'           # 'low' | 'medium' | 'high' (with thinking off, no higher)
claude_protocol_timeout_s = 8.0          # give up on a request after this long

# EMSTinyBERT settings (used when protocol_backend == 'tinybert')
protocol_model_device = 'cuda' # 'cuda' or 'cpu'
protocol_model_type = 'DKEC-TinyClinicalBERT' # CognitiveEMS
# # EMSAssist

# -- Audio Recording Option -----
hardcoded = False
recording_name = '000_190105'
video_name = 'scenario_1'

# -- Whisper configuration ---
whisper_model_size = "finetuned-base-v203"
# whisper_model_size = "base.en"
# whisper_model_size = "finetuned-tiny-v111"

PATH_TO_WHISPER_CPP_FOLDER = "/home/cogems_nist/Desktop/CognitiveEMS/Pipeline/EMS_Whisper/whisper.cpp"
num_threads = 4
step = 4000   # ms of new audio per transcription pass
length = 8000  # ms of audio context per pass (4000 was too short; 16000 re-emits each sentence 3x)
keep_ms = 200 #audio to keep from previous step in ms

# -- EMS Vision configuration ------
vision_model_type = 'openai/clip-vit-base-patch32'

# Activity recognition (EMS_Vision/claude_activity.py); also switchable in the GUI:
#   'local'  - the local model in the inference container only
#   'cloud'  - Claude names the action from a short clip (any EMS action, incl.
#              stroke checks, vitals, ECG); the local model is used only if
#              Claude is unavailable. Needs ANTHROPIC_API_KEY and internet.
#   'hybrid' - local model; Claude is asked only while the local model is unsure
#              (score < 0.6 or no_action, which is also how actions it doesn't
#              know look) and replaces the label when confident.
#              ~$0.11-0.19 per 3 min of video vs ~$0.52 for 'cloud' (Opus 5.5).
activity_backend = 'hybrid'

# Claude settings (used when activity_backend is 'cloud' or 'hybrid')
claude_activity_model = 'claude-opus-5-5'  # most accurate of the models tested on the demo runs; ~1.2 s per reply
claude_activity_effort = 'low'
claude_activity_frames = 3          # frames per request, spread over claude_activity_span_s, newest last
claude_activity_span_s = 2.0
claude_activity_budget_usd = 5.0    # per session (Start to Stop), then local only. 0 = no cap

# ========EXPERIMENT CONFIGS ============================================================

evaluation = False
speech_standalone = False
protocol_standalone = False
action_standalone = False
endtoendspv = False #speech+protocol+vision

num_trials = 1
# -- Whisper configuration ---
whisper_model_sizes = [
    #  "finetuned-base-final",
    #  "finetuned-tiny-final",
     "base-finetuned-wo-synth", #f
     "tiny-finetuned-wo-synth", #f
    #  "finetuned-tiny-v100",
    #  "finetuned-tiny-v101",
    #  "finetuned-tiny-v102",
    #  "finetuned-tiny-v103",
    #  "finetuned-tiny-v104",
    #  "finetuned-tiny-v105",
    #  "finetuned-tiny-v106",
    #  "finetuned-tiny-v107",
    #  "finetuned-tiny-v108",
    #  "finetuned-tiny-v109",
    #  "finetuned-tiny-v110",
     "finetuned-tiny-v111", #f
    #  "finetuned-tiny-v112",
    #  "finetuned-tiny-v113",
    #  "finetuned-base-v200",
    #  "finetuned-base-v201",
    #  "finetuned-base-v202",
     "finetuned-base-v203",
    #  "finetuned-base-v204",
    #  "finetuned-base-v205",
    #  "finetuned-base-v206",
    #  "finetuned-base-v207",
    #  "finetuned-base-v208",
    # "tiny-finetuned-v20",
    # "tiny-finetuned-v21",
    # "tiny-finetuned-v22",
    # "tiny-finetuned-v23",
    # "tiny-finetuned-v24",
    # "tiny-finetuned-v25",
    # "tiny-finetuned-v26",
    # "base-wo-emsassist",
    # "base-wo-synth-v1",
    # "tiny-wo-synth-v1",
    # "base-finetuned-v6",
    # "base-finetuned-v5",
    # "base-finetuned-v4",
    # "base-finetuned-v3", 
    # "base-finetuned-v2",
    # "tiny-finetuned-v5",
    # "tiny-finetuned-v4",
    # "tiny-finetuned-v3",
    # "tiny-finetuned-v2", 
    #"tiny-finetuned",
     "tiny.en", #baseline
     "base.en", #baseline
    # "base-finetuned" #best
]

if not endtoendspv:
    recordings_to_test = [
         '000_190105',
         '001_190105',
        '002_190105',
        '003_190105',
        '004_190105',
        '005_190105',
        '006_190105',
        '007_190105',
        '008_190105',
        '009_190105',
        '010_190105',
        '011_190105',
        "scenario_1",
        "scenario_2",
        "scenario_3",
        "scenario_4",
        "scenario_5",
        "scenario_6",
        "scenario_7",
        "scenario_8",
    ]

else:
    recordings_to_test = [  # audio + video e2e recordings
        "scenario_1",
        "scenario_2",
        "scenario_3",
        "scenario_4",
        "scenario_5",
        "scenario_6",
        "scenario_7",
        "scenario_8"
    ]

# --- global variables used during end to end eval ----
trial_data = dict()
vision_data = dict()
time_stamp = None
directory = None
image_directory = None
trial_num = None
curr_recording = None




# --- Network configurations ----

smartwatch_ip = "172.27.150.154"
smartwatch_port = 7889

smartglass_ip = ""
smartglass_port = 8889





# -- EMS Vision configuration ------
detr_version = "ems" #ems, or base
objectDetectionBoxesenabled = True
detr_threshold = 0.4

# --- socketio config ---
socketio_ipaddr  = 'http://localhost:5000'
feedback_topic = 'feedback'
