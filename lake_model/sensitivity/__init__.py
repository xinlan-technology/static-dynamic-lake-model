"""Module 7 of the workflow: grouped SHAP values under three groupings of the inputs, and the final fit repeated
with and without the embedding. The outputs go to the subfolder sensitivity/ (FOLDER) of the run folder."""

# analysis/ reads these constants and runs without torch, so this module imports nothing
FOLDER = 'sensitivity'  # subfolder of the run folder
EMBEDDING_FITS = {'with_embedding': True, 'without_embedding': False}  # fit name -> whether the fit uses the embedding
GROUPINGS = ('physics', 'merged', 'source')  # groupings of the inputs for the grouped SHAP values
MERGE_THRESHOLD = 0.7  # groups linked by an input pair with |r| >= this are merged
