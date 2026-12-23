import logging
from logging.handlers import RotatingFileHandler
import os
import threading
from global_values import debug, cut_log

_HANDLER_LOCK = threading.Lock()
_SHARED_FILE_HANDLERS = {}
_SHARED_CONSOLE_HANDLER = None

class Logger:
    def __init__(self, name, level=logging.DEBUG, log_file="app.log", root='./'):
        """Initialize the logger with a specific name and level."""
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.logger.propagate = False
        self.log_file = log_file
        self.formatter = logging.Formatter('---------------------------- %(asctime)s - %(name)s - %(levelname)s ---------------------------- \n%(message)s')
        self.root = root
        if not os.path.exists(self.root):
            os.makedirs(self.root)
        self.FIRST_N_LINES = 2
        self.LAST_N_LINES = 10
        self.MAX_LINES = self.FIRST_N_LINES + self.LAST_N_LINES
        self.log_silent = False

        os.makedirs(self.root, exist_ok=True)

        # Reuse shared handlers to avoid Windows file-rotation conflicts
        # when many logger names write to the same log file.
        global _SHARED_CONSOLE_HANDLER
        with _HANDLER_LOCK:
            file_path = os.path.abspath(os.path.join(self.root, self.log_file))
            if file_path not in _SHARED_FILE_HANDLERS:
                file_handler = RotatingFileHandler(
                    file_path,
                    maxBytes=1024 * 1024 * 5,
                    backupCount=5,
                    encoding='utf-8',
                    delay=True,
                )
                file_handler.setLevel(level)
                file_handler.setFormatter(self.formatter)
                _SHARED_FILE_HANDLERS[file_path] = file_handler
            file_handler = _SHARED_FILE_HANDLERS[file_path]
            if file_handler not in self.logger.handlers:
                self.logger.addHandler(file_handler)

            if _SHARED_CONSOLE_HANDLER is None:
                _SHARED_CONSOLE_HANDLER = logging.StreamHandler()
                _SHARED_CONSOLE_HANDLER.setLevel(level)
                _SHARED_CONSOLE_HANDLER.setFormatter(self.formatter)
            if _SHARED_CONSOLE_HANDLER not in self.logger.handlers:
                self.logger.addHandler(_SHARED_CONSOLE_HANDLER)

    def get_logger(self):
        """Return the configured logger."""
        return self.logger
    
    def cut_last_tbl(self, msg):
        
        lines = msg.split('\n')
        last_beg, last_end = -1, -1
        for i, line in enumerate(lines):
            if line.strip() == '/*':
                last_beg = i
            if line.strip() == '*/':
                last_end = i
        
        if last_beg >= last_end:
            return msg
        
        # cut the table, only keep the first 1 lines and last 1 lines
        new_prompt = '\n'.join(lines[:last_beg+4] + ['......'] + lines[last_end-1:])

        return new_prompt
    
    def log_message(self, level='debug', msg='', line_limit=cut_log):
        if not debug or self.log_silent:
            return
        lines = str(msg).split('\n')    
        if line_limit and self.MAX_LINES>0 and len(lines) > self.MAX_LINES:
            msg = self.cut_last_tbl(msg = str(msg))
            lines = msg.split('\n')    
            lines = lines[:self.FIRST_N_LINES] + ['......'] + lines[-self.LAST_N_LINES:]
            msg = '\n'.join(lines)
        
        if level == 'debug':
            self.logger.debug(msg=msg)
        elif level == 'info':
            self.logger.info(msg)
        elif level == 'warning':
            self.logger.warning(msg)
        elif level == 'error':
            self.logger.error(msg=msg)
        elif level == 'critical':
            self.logger.critical(msg)
