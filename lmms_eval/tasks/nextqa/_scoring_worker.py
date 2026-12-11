from concurrent.futures import ThreadPoolExecutor

# The YAML loader can execute utils.py separately for each split. Share one
# worker so pywsd's process-wide Wn connection stays on the thread that opens it.
scoring_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lmms-nextqa-wups")
