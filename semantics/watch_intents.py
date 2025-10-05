
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import time, os
from helper_mistral import DynamicIntentStore

class IntentFileHandler(FileSystemEventHandler):
    def __init__(self, path, store):
        super().__init__()
        self.path = os.path.abspath(path)
        self.store = store

    def on_modified(self, event):
        if os.path.abspath(event.src_path) == self.path:
            self.store.replace_from_json(self.path)
            print(f"[watchdog] intents recarregadas: version={self.store.version}")

def start_watch(path: str, store: DynamicIntentStore):
    handler = IntentFileHandler(path, store)
    obs = Observer()
    obs.schedule(handler, os.path.dirname(os.path.abspath(path)) or ".", recursive=False)
    obs.start()
    print("[watchdog] observando alterações em", path)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        obs.stop()
    obs.join()
