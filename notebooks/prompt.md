
# A. 
I want you to work a new notebook in `notebook/`, called `03_codec`. This will give an overview and comparison between the codecs. 

In particular, take inspiration from `codecs` and make it better. 

# 1. Overview 
General overview of codec information, size, etc. 

# 2. Comparison
* Compare the spectogram of the reconstructed audio for a few clip, plotting a grid comparison (like in codecs), but also a few playable audios.
* Do artifact checks like in `dataset_preprocessing`, do it on a subset of validation. 
* your choice of the size that make sense to compare (a subset of a split?)

3. Classification comparison
* Compare their roundtrip classification quality like at the end of codecs
* Consider other metrics in `src/eval/metrics` that would make sense here for this job. 


# C. General important
* Use as much as you can already present functions in `utils/` and `viewer/`
* avoid reformulating / recomputing the dataset, but consider liek the dataset are already ready `data/`
* Take strong inpsiration from the already present notebooks, in particular dataset_old and dataset_preprocessing
* Try to use the same audio examples when comparing one to the other!
* avoid excessive verbose code or unnnatural one, focusing on a more simple but complete notebook just for analysis, where one could read the code clearly and reproduce it. 
