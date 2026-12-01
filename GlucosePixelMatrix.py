import os
import subprocess
import requests
import time
import json
import datetime
import logging
from logging.handlers import RotatingFileHandler
from typing import List
from http.client import RemoteDisconnected
from util import GlucoseItem, IobItem, TreatmentItem, ExerciseItem, TreatmentEnum, EntrieEnum, utc_to_local, entry_local_time
from PixelMatrix import PixelMatrix
import bisect
from google_calendar import GoogleCalendarSync

class SecretRedactingFilter(logging.Filter):
    """Replace known secrets (the Nightscout token) in every log line, including
    request URLs that `requests` embeds in its exception messages."""

    def __init__(self):
        super().__init__()
        self.secrets: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        if self.secrets:
            message = record.getMessage()
            for secret in self.secrets:
                message = message.replace(secret, "***")
            record.msg, record.args = message, None
        return True


log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
log_file = 'app.log'
handler = RotatingFileHandler(log_file, maxBytes=5*1024*1024, backupCount=5)
handler.setFormatter(log_formatter)
secret_filter = SecretRedactingFilter()
handler.addFilter(secret_filter)

logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.addHandler(handler)


class NightscoutConnectionError(Exception):
    """Raised when Nightscout cannot be reached after all retry attempts."""


def get_nightmode() -> bool:
    """Determine if current time is in night mode.

    Returns:
        bool: True if current time is night mode (22:00-06:59)
    """
    DAY_START = 7
    DAY_END = 21
    current_time = datetime.datetime.now()
    return current_time.hour < DAY_START or current_time.hour > DAY_END


class GlucoseMatrixDisplay:
    """Main application class for continuous glucose monitoring on LED matrix."""
    def __init__(self, config_path=os.path.join('configurator', 'config.json'), matrix_size=32, min_glucose=60, max_glucose=180):
        """Initialize the glucose matrix display system.
        
        Args:
            config_path: Path to configuration JSON file
            matrix_size: Size of LED matrix (default 32x32)
            min_glucose: Minimum glucose value for scaling (mg/dL)
            max_glucose: Maximum glucose value for scaling (mg/dL)
        """
        self.pixelMatrix = None
        self.matrix_size = matrix_size
        self.min_glucose = min_glucose
        self.max_glucose = max_glucose
        self.PIXEL_INTERVAL = 5
        self.RUN_COMMAND_MAX_COUNT = 600
        self.config_path = os.path.abspath(config_path)
        self.config = self.load_config(config_path)
        self.arrow = ''
        self.first_glucose_entry = GlucoseItem(EntrieEnum.SGV, 0, datetime.datetime.now())
        self.second_glucose_entry = GlucoseItem(EntrieEnum.SGV, 0, datetime.datetime.now())
        self.formatted_entries: List[GlucoseItem] = []
        self.formatted_treatments: List[TreatmentItem | ExerciseItem] = []
        self.formatted_basal: List[TreatmentItem] = []
        self.iob_list: List[IobItem] = []
        self.newer_id = None
        self.display_action = None
        self.matrix_client = None
        self.rendered_state = None
        self.rendered_dim = 1.0
        self.showing_fixed_image = False
        self.http = requests.Session()
        self.last_night_state = None
        self.run_command_count = 0
        self.stale_data_displayed = False
        self.last_stale_render = None
        self._load_config_values()
        self._setup_paths()
        self.google_calendar = self._setup_google_calendar()
        if self.image_out == "led matrix" and self.os != "windows": self.unblock_bluetooth()

    def load_config(self, config_path) -> dict:
        """Load configuration from JSON file.
        
        Args:
            config_path: Path to the configuration file
            
        Returns:
            dict: Configuration dictionary
            
        Raises:
            Exception: If file cannot be loaded or parsed
        """
        try:
            logging.info(f"Loading configuration from {config_path}")
            if not os.path.exists(config_path):
                logging.error(f"Config not found: {config_path}")
                raise FileNotFoundError(config_path)

            with open(config_path, 'r', encoding='utf-8') as file:
                config = json.load(file)
                redacted = {k: ("***" if k == "token" else v) for k, v in config.items()}
                logging.info(f"Configuration loaded successfully: {redacted}")
                return config
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logging.error(f"Error loading configuration file: {e}")
            raise Exception(f"Error loading configuration file: {e}")
        
    def _load_config_values(self):
        """Extract and set configuration values from loaded config."""
        self.ip = self.config.get('ip')
        token = self.config.get('token')
        if token:
            secret_filter.secrets.add(str(token))
        base_url = str(self.config.get('url') or '').rstrip('/')
        self.url_entries = f"{base_url}/entries.json?token={token}&count=150"
        self.url_treatments = f"{base_url}/treatments.json?token={token}&count=10"
        self.url_ping_entries = f"{base_url}/entries.json?token={token}&count=1"
        self.url_iob = f"{base_url}/properties/iob?token={token}"
        # "bondary" is the misspelling older READMEs and configs used.
        self.GLUCOSE_LOW = self.config.get('low boundary glucose', self.config.get('low bondary glucose')) or 70
        self.GLUCOSE_HIGH = self.config.get('high boundary glucose', self.config.get('high bondary glucose')) or 160
        self.os = self.config.get('os', 'linux').lower()
        self.image_out = self.config.get('image out', 'led matrix')
        self.night_brightness = self.normalize_brightness(self.config.get('night_brightness'))
        # The display cannot go below 5%, so at night the image colours can be
        # scaled down as well (percent; 100 leaves them unchanged).
        self.night_image_brightness = self.normalize_image_brightness(self.config.get('night_image_brightness'))
        # Age of the newest reading after which the display marks the data as stale.
        self.stale_minutes = self.config.get('stale_minutes', 15)
        self.max_time = self.stale_minutes * 60 * 1000  # milliseconds
        self.PLOT_GLUCOSE_INTERVALS: bool = self.config.get('plot glucose intervals', True)
        
        # Add time configuration
        self.show_time = self.config.get('show_time', False)
        self.time_format = self.config.get('time_format', 'HH:MM')
        self.time_position = self.config.get('time_position', 'top-right')
        self.time_color_fade = self.config.get('time_color_fade', 0.3)
        self.google_calendar_enabled = self.config.get('google_calendar_enabled', False)
        self.google_calendar_id = self.config.get('google_calendar_id', 'primary')
        self.google_calendar_credentials = self.config.get('google_calendar_credentials', 'credentials.json')
        self.google_calendar_token = self.config.get('google_calendar_token', 'calendar_token.json')

    MIN_BRIGHTNESS = 5  # the display rejects anything below 5%
    DEFAULT_NIGHT_BRIGHTNESS = 10

    @classmethod
    def normalize_brightness(cls, value) -> int:
        """Night brightness as a percent the display accepts (5-100).

        Older configs stored a fraction (0.1 for 10%); values below 1 are read
        that way. A missing or invalid value falls back to 10%.
        """
        try:
            value = float(value)
        except (TypeError, ValueError):
            return cls.DEFAULT_NIGHT_BRIGHTNESS
        if 0 < value < 1:
            value *= 100
        return max(cls.MIN_BRIGHTNESS, min(100, round(value)))

    MIN_IMAGE_BRIGHTNESS = 10

    @classmethod
    def normalize_image_brightness(cls, value) -> int:
        """Night image colour scale as a percent (10-100); missing or invalid means 100 (off)."""
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 100
        if 0 < value < 1:
            value *= 100
        return max(cls.MIN_IMAGE_BRIGHTNESS, min(100, round(value)))

    def _image_dim(self) -> float:
        """Colour scale factor for the image drawn right now."""
        if self.night_image_brightness >= 100 or not get_nightmode():
            return 1.0
        return self.night_image_brightness / 100

    def _setup_paths(self):
        """Initialize file paths for images and outputs."""
        self.NO_DATA_IMAGE_PATH = os.path.join('images', 'nocgmdata.png')
        self.NO_WIFI_IMAGE_PATH = os.path.join('images', 'no_wifi.png')
        self.OUTPUT_IMAGE_PATH = os.path.join("temp", "output_image.png")
        self.CONFIG_EXAMPLE_JSON_PATH = os.path.join('configurator', 'config.example.json')

    def _setup_google_calendar(self):
        if not self.google_calendar_enabled:
            return None
        project_root = os.path.dirname(os.path.dirname(self.config_path))

        def project_path(path: str) -> str:
            return path if os.path.isabs(path) else os.path.join(project_root, path)

        return GoogleCalendarSync(
            calendar_id=self.google_calendar_id,
            credentials_path=project_path(self.google_calendar_credentials),
            token_path=project_path(self.google_calendar_token),
            low_boundary=self.GLUCOSE_LOW,
            high_boundary=self.GLUCOSE_HIGH,
        )

    def sync_google_calendar(self) -> None:
        if self.google_calendar is None or not self.first_glucose_entry.glucose:
            return
        try:
            self.google_calendar.sync(
                self.first_glucose_entry.glucose,
                self.first_glucose_entry.direction,
                self.calc_glucose_difference(),
            )
            logging.info("Google Calendar event synchronized.")
        except Exception as error:
            logging.error(f"Google Calendar synchronization failed: {error}")
               
    def update_glucose_command(self, image_path=None, stale_data=False, fetch_data=True):
        """Update the LED matrix with latest glucose data.
        
        Args:
            image_path: Optional path to specific image file to display
        """
        logging.info("Updating glucose command.")
        if fetch_data:
            self.json_entries_data = self.fetch_json_data(self.url_entries)
            self.json_treatments_data = self.fetch_json_data(self.url_treatments)
            self.json_iob = self.fetch_json_data(self.url_iob)

        state = None
        if getattr(self, "json_entries_data", None):
            self.parse_matrix_values()
            # Capture once so the drawn counter and the recorded state always agree.
            state = self._display_state()
            self._set_pixels_time()
            self.pixelMatrix = self.build_pixel_matrix(stale_data=stale_data, reading_age=state[1])

            self.reset_formmated_jsons()

        self.showing_fixed_image = bool(image_path)
        if image_path:
            output_path = image_path
        elif self.pixelMatrix is None:
            logging.error("No cached glucose data is available to render.")
            return
        else:
            output_path = self.OUTPUT_IMAGE_PATH
            self.rendered_dim = self._image_dim()
            self.pixelMatrix.generate_image(output_path, dim=self.rendered_dim)
            self.rendered_state = state or self._display_state()
        self.display_action = ("image", output_path)
        logging.info(f"Output generated and saved as {output_path}")

    def reading_age_minutes(self) -> int:
        """Whole minutes since the last glucose reading (0 if none yet)."""
        if not self.first_glucose_entry.glucose:
            return 0
        age = datetime.datetime.now() - self.first_glucose_entry.date
        return max(0, int(age.total_seconds() // 60))

    def _display_state(self):
        """What the minute-based indicators currently show: the clock minute (if
        shown) and the reading-age counter. A change means a redraw is due."""
        now = datetime.datetime.now()
        clock_minute = now.replace(second=0, microsecond=0) if self.show_time else None
        age = min(self.reading_age_minutes(), PixelMatrix.READING_AGE_PIXELS)
        return clock_minute, age

    def _poll_interval(self, default: float = 5.0) -> float:
        """Seconds until the next poll: normally 5 s, but wake right after the
        clock minute or the reading-age minute changes, so both flip on time."""
        now = datetime.datetime.now()
        wake = default
        if self.show_time:
            wake = min(wake, 60 - now.second - now.microsecond / 1_000_000)
        age = self.reading_age_minutes()
        if self.first_glucose_entry.glucose and age < PixelMatrix.READING_AGE_PIXELS:
            next_age_minute = self.first_glucose_entry.date + datetime.timedelta(minutes=age + 1)
            wake = min(wake, (next_age_minute - now).total_seconds())
        return max(0.2, wake + 0.2) if wake < default else default

    def refresh_display_if_needed(self) -> bool:
        """Redraw with cached data when the clock minute or the reading-age counter
        changes, so both stay correct even when no new reading arrives for a while.

        Returns:
            bool: True if the display was redrawn
        """
        if self.showing_fixed_image or self.pixelMatrix is None:
            return False
        if not getattr(self, "json_entries_data", None):
            return False
        if self.rendered_state == self._display_state() and self.rendered_dim == self._image_dim():
            return False
        logging.info("Clock, reading age or night dimming changed, redrawing.")
        self.update_glucose_command(stale_data=self.stale_data_displayed, fetch_data=False)
        self.run_command()
        return True

    def _get_matrix_client(self):
        """Return the shared persistent Bluetooth client, creating it on first use."""
        if self.matrix_client is None:
            from idotmatrix import MatrixClient
            self.matrix_client = MatrixClient(self.ip)
        return self.matrix_client

    def run_command(self) -> bool:
        """Send the pending display action over the persistent Bluetooth connection.

        Returns:
            bool: True if the action reached the display (or there was nothing to send)
        """
        if self.image_out != "led matrix":
            logging.info("Image output is not 'led matrix', skipping display update.")
            return True
        if self.display_action is None:
            return True
        kind, value = self.display_action
        logging.info(f"Sending '{kind}' over persistent BLE connection: {value}")
        try:
            client = self._get_matrix_client()
            if kind == "image":
                client.set_image(value)
            elif kind == "brightness":
                client.set_brightness(int(value))
            elif kind == "reset":
                client.reset()
            else:
                raise ValueError(f"Unknown display action: {kind}")
            logging.info(f"Persistent BLE '{kind}' sent, with last glucose: {self.first_glucose_entry}")
            self.increase_command_run_count()
            return True
        except Exception as e:
            logging.error(f"Persistent BLE '{kind}' failed: {e}")
            return False

    def set_command(self, action):
        """Set the pending display action.

        Args:
            action: (kind, value) tuple; kind is image, brightness or reset
        """
        self.display_action = action

    def run_command_in_loop(self):
        """Main application loop - continuously fetch and display glucose data."""
        logging.info("Starting command loop.")
        last_communication = datetime.datetime.now()
        
        while True:
            try:
                ping_entries = self.fetch_json_data(self.url_ping_entries)
                ping_json = ping_entries[0] if ping_entries else None
                time_since_last_communication = (datetime.datetime.now() - last_communication).total_seconds()
                logging.debug(f"Time since last communication: {time_since_last_communication:.2f} seconds")
                
                if self.is_run_command_count_exceeded():
                    logging.info("Run command count exceeded, resetting command.")
                    self.run_reset_command()
                    self.reset_run_command_count()

                if self.last_night_state is None or self.has_day_shift_changed(self.last_night_state):
                    night_mode = get_nightmode()
                    # Only remember the state once the display took it; a failed
                    # send is retried on the next pass instead of next shift change.
                    if self.run_set_brightness_command(night_mode):
                        self.last_night_state = night_mode

                if not ping_json or self.is_old_data(ping_json, self.max_time, logging_enabled=True):
                    now = datetime.datetime.now()
                    if (self.last_stale_render is not None and
                            (now - self.last_stale_render).total_seconds() < 60):
                        self.refresh_display_if_needed()
                        time.sleep(self._poll_interval())
                        continue
                    logging.info("Old or missing data detected, displaying stale data.")
                    self.update_glucose_command(stale_data=True)
                    self.run_command()
                    # Re-rendered every minute while stale; the calendar only needs
                    # the first one, as the reading itself has not changed.
                    if not self.stale_data_displayed:
                        self.sync_google_calendar()
                    self.stale_data_displayed = True
                    self.last_stale_render = now

                elif ping_json.get("_id") != self.newer_id or time_since_last_communication > 330:
                    logging.info("New data detected." if ping_json.get("_id") != self.newer_id else "No new data, but time since last communication exceeded threshold.")
                    self.update_glucose_command()
                    self.run_command()
                    self.sync_google_calendar()
                    self.newer_id = ping_json.get("_id")
                    last_communication = datetime.datetime.now()
                    self.stale_data_displayed = False
                    self.last_stale_render = None
                else:
                    self.refresh_display_if_needed()
                time.sleep(self._poll_interval())
            except NightscoutConnectionError as e:
                logging.error(
                    "Nightscout/Internet unavailable after retries; the router may still be powered on: %s",
                    e,
                )
                try:
                    self.update_glucose_command(
                        image_path=self.NO_WIFI_IMAGE_PATH,
                        fetch_data=False,
                    )
                    self.run_command()
                except Exception as display_error:
                    logging.error(f"Unable to display internet error image: {display_error}")
                time.sleep(60)
            except Exception as e:
                logging.error(f"Error in the loop: {e}")
                logging.info(f"Pixel Matrix: {self.pixelMatrix}")
                if getattr(self, "json_entries_data", None):
                    try:
                        logging.info("Displaying cached glucose data as stale.")
                        self.update_glucose_command(stale_data=True, fetch_data=False)
                        self.run_command()
                        self.sync_google_calendar()
                        self.last_stale_render = datetime.datetime.now()
                    except Exception as stale_error:
                        logging.error(f"Unable to display cached glucose data: {stale_error}")
                time.sleep(60)

    def increase_command_run_count(self) -> None:
        """Increment the count of executed commands."""
        self.run_command_count += 1
    
    def is_run_command_count_exceeded(self) -> bool:
        """Check if the command run count exceeds the maximum allowed.
        
        Returns:
            bool: True if run command count exceeds the limit
        """
        count = self.RUN_COMMAND_MAX_COUNT
        if self.run_command_count > count:
            logging.info(f"Command run count ({self.run_command_count}) is higher than {count}.")
            return True
        else:
            return False

    def reset_run_command_count(self) -> None:
        """Reset the command run count to zero."""
        logging.info("Resetting run command count.")
        self.run_command_count = 0

    def run_reset_command(self):
        """Send reset command to LED matrix to clear due to memory limitation of the IDot matrix."""
        logging.info("Running reset command.")
        self.set_command(("reset", None))
        self.run_command()
        # The reset sequence ends with a brightness command of 80%, so the night
        # brightness is lost; force it to be sent again on this pass.
        self.last_night_state = None

    def run_set_brightness_command(self, night_mode=None) -> bool:
        """Send Adjust LED matrix brightness based on day/night mode.

        Returns:
            bool: True if the display accepted the brightness
        """
        if night_mode is None:
            night_mode = get_nightmode()
        brightness = self.night_brightness if night_mode else 100
        logging.info(f"Setting brightness to {brightness}% ({'night' if night_mode else 'day'} mode).")
        self.set_command(("brightness", brightness))
        return self.run_command()

    def reset_formmated_jsons(self):
        """Clear the formatted data arrays for next update cycle."""
        self.formatted_entries = []
        self.formatted_treatments = []
        self.formatted_basal = []

    def fetch_json_data(self, url, retries=5, delay=10, fallback_delay=300):
        """Fetch JSON data from Nightscout server with retry logic.
        
        Args:
            url: API endpoint URL
            retries: Number of retry attempts
            delay: Delay between retries (seconds)
            fallback_delay: Extended delay after max retries (seconds)
            
        Returns:
            dict: JSON response data
        """
        attempt = 0
        last_error = None
        while True:
            try:
                safe_url = url.split("?", 1)[0]  # never log the token
                logging.debug(f"Fetching {safe_url}")
                # A shared Session reuses the HTTPS connection instead of a new TLS
                # handshake on every 5-second poll (noticeable on a Pi Zero).
                response = self.http.get(url, timeout=10)
                response.raise_for_status()
                return response.json()

            except RemoteDisconnected as e:
                logging.error(f"Remote end closed connection on attempt {attempt + 1}: {e}")
                last_error = e

            except requests.exceptions.ConnectionError as e:
                logging.error(f"Connection error on attempt {attempt + 1}: {e}")
                last_error = e

            except requests.exceptions.Timeout as e:
                logging.error(f"Request timed out on attempt {attempt + 1}: {e}")
                last_error = e

            except requests.exceptions.RequestException as e:
                logging.error(f"Error fetching data on attempt {attempt + 1}: {e}")
                last_error = e

            # Handle retries and delays
            attempt += 1
            if attempt < retries:
                logging.info(f"Retrying in {delay} seconds... (Attempt {attempt} of {retries})")
                time.sleep(delay)
            else:
                logging.error(f"Max retries ({retries}) reached. Returning control to the display loop.")
                if isinstance(last_error, (RemoteDisconnected, requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
                    raise NightscoutConnectionError(f"Unable to reach {safe_url}") from last_error
                raise last_error

    def set_arrow(self):
        """Extract glucose trend arrow from latest SGV entry."""
        for item in self.formatted_entries:
            if item.type == EntrieEnum.SGV:
                self.arrow = item.direction
                break

    def parse_matrix_values(self):
        """Process all fetched data into display-ready format."""
        self.generate_list_from_entries_json()
        self.generate_list_from_treatments_json()
        self.extract_first_and_second_value()
        self.set_arrow()
        self.delete_outdated_iob_items()
        self.insert_iob_item_from_json()
        
    def has_day_shift_changed(self, previus_nightmode: bool):
        """Check if day/night mode has changed since last update.
        
        Args:
            previus_nightmode: Previous night mode state
            
        Returns:
            bool: True if mode has changed
        """
        night_mode = get_nightmode()
        return night_mode != previus_nightmode

    def build_pixel_matrix(self, stale_data=False, reading_age=None) -> PixelMatrix:
        """Construct the complete pixel matrix with all data visualizations.
        
        Returns:
            PixelMatrix: Configured matrix ready for display
        """
        bolus_with_x_values, carbs_with_x_values, basal_with_x_values = self.get_treatments_x_values()

        exercise_indexes = self.get_exercises_index()
        interpolated_iob_items = self.get_interpolated_iob_series()

        pixelMatrix = PixelMatrix(self.matrix_size, self.min_glucose, self.max_glucose, self.GLUCOSE_LOW, self.GLUCOSE_HIGH, self.night_brightness, self.PIXEL_INTERVAL)
        pixelMatrix.set_formmated_entries(self.formatted_entries)
        pixelMatrix.average_entries_by_time(self.formatted_entries)
        pixelMatrix.set_formmated_treatments(self.formatted_treatments) 
        pixelMatrix.set_frommated_basal(self.formatted_basal)
        
        pixelMatrix.set_arrow(self.arrow)
        pixelMatrix.set_glucose_difference()

        
        pixelMatrix.draw_hour_indicators()
        pixelMatrix.draw_glucose_boundaries()
        pixelMatrix.draw_reading_age(self.reading_age_minutes() if reading_age is None else reading_age)
        
        pixelMatrix.draw_iob(interpolated_iob_items)
        pixelMatrix.draw_carbs(carbs_with_x_values)
        pixelMatrix.draw_bolus(bolus_with_x_values)
        pixelMatrix.draw_basal(basal_with_x_values)
        pixelMatrix.draw_exercise(exercise_indexes)
        
        if self.PLOT_GLUCOSE_INTERVALS: pixelMatrix.draw_glucose_intervals()
        pixelMatrix.draw_entries()
        
        if self.show_time or stale_data:
            pixelMatrix.draw_corner_time(
                position=self.time_position,
                format_type=self.time_format
            )

        if stale_data:
            pixelMatrix.draw_stale_indicator()
        
        pixelMatrix.display_glucose_on_matrix(self.first_glucose_entry.glucose)

        return pixelMatrix

    def extract_first_and_second_value(self):
        """Extract the two most recent glucose values."""
        first_value_saved_flag = False
        for item in self.formatted_entries:
            if item.type == EntrieEnum.SGV and not first_value_saved_flag:
                self.first_glucose_entry = item
                first_value_saved_flag = True
                continue
            if item.type == EntrieEnum.SGV:
                self.second_glucose_entry = item
                break
        return self.first_glucose_entry, self.second_glucose_entry

    def get_exercises_index(self) -> set[int]:
        """Calculate pixel indexes for exercise periods overlapping the matrix window.
        
        Returns:
            set[int]: Indexes (0...matrix_size-1) representing times where exercise periods overlap pixels.
        """
        exercise_indexes: set[int] = set()

        def clamp(idx: int) -> int:
            return max(0, min(idx, self.matrix_size - 1))

        if not self.pixels_time:
            return exercise_indexes

        # Matrix time boundaries (newest at index 0, oldest at index -1)
        newest_time = self.pixels_time[0]
        oldest_time = self.pixels_time[-1]

        for treatment in self.formatted_treatments:
            if treatment.type != TreatmentEnum.EXERCISE:
                continue

            start_time = treatment.date
            end_time = start_time + datetime.timedelta(minutes=treatment.amount)

            # Skip if exercise is completely outside the matrix window
            if end_time < oldest_time or start_time > newest_time:
                continue

            # Clamp exercise times to fit inside visible window
            clamped_start = max(start_time, oldest_time)
            clamped_end = min(end_time, newest_time)

            # Map clamped times to pixel indexes
            start_idx = clamp(self._find_closest_date_index(clamped_start, self.pixels_time))
            end_idx = clamp(self._find_closest_date_index(clamped_end, self.pixels_time))

            if start_idx > end_idx:
                start_idx, end_idx = end_idx, start_idx

            # Add all indexes for this exercise period
            exercise_indexes.update(range(start_idx, end_idx + 1))

        return exercise_indexes

    def generate_list_from_entries_json(self):
        """Convert JSON entries data to GlucoseItem objects.
        """
        for item in self.json_entries_data:
            treatment_date = entry_local_time(item)
            if treatment_date is None:
                continue
            if treatment_date <datetime.datetime.now() - datetime.timedelta(minutes= self.matrix_size * self.PIXEL_INTERVAL + self.PIXEL_INTERVAL / 2):
                break
            if item.get("type") == EntrieEnum.SGV:
                self.formatted_entries.append(GlucoseItem(EntrieEnum.SGV,
                                                          int(item.get(EntrieEnum.SGV)),
                                                          treatment_date,
                                                          item.get("direction")))
            elif item.get("type") == EntrieEnum.MBG:
                self.formatted_entries.append(GlucoseItem(EntrieEnum.MBG,
                                                          int(item.get(EntrieEnum.MBG)),
                                                          treatment_date))

    def generate_list_from_treatments_json(self):
        """Convert JSON treatments data to TreatmentItem and ExerciseItem objects."""
        for item in self.json_treatments_data:
            if not item.get("created_at"):
                continue
            # created_at is UTC for every uploader, so converting it to the machine's
            # local time replaces the old utcOffset / xDrip4iOS special cases.
            time = utc_to_local(item["created_at"])
            if item.get("eventType") == TreatmentEnum.CARBS.value:
                if not item.get("carbs"):
                    continue
                self.formatted_treatments.append(TreatmentItem(item.get("_id"),
                                                               TreatmentEnum.CARBS,
                                                               time,
                                                               item.get("carbs")))
            elif item.get("eventType") == TreatmentEnum.BOLUS.value:
                if not item.get("insulin"):
                    continue
                self.formatted_treatments.append(TreatmentItem(item.get("_id"),
                                                               TreatmentEnum.BOLUS,
                                                               time,
                                                               item.get("insulin")))
            elif item.get("eventType") == TreatmentEnum.EXERCISE.value:
                if not item.get("duration"):
                    continue
                self.formatted_treatments.append(ExerciseItem(TreatmentEnum.EXERCISE,
                                                              time,
                                                              int(item.get("duration"))))
            elif item.get("eventType") == TreatmentEnum.BASAL.value:
                self.formatted_basal.append(TreatmentItem(item.get("_id"),
                                                                TreatmentEnum.BASAL,
                                                                time,
                                                                item.get("notes")))
    
    def calc_glucose_difference(self) -> int:
        """
        Calculate glucose difference between the most recent glucose value
        and the interpolated value 5 minutes before.
        Handles irregular intervals by linear interpolation.
        """
        if not self.formatted_entries or len(self.formatted_entries) < 2:
            return 0

        # most recent entry
        first = self.extract_first_and_second_value()[0]
        target_time = first.date - datetime.timedelta(minutes=5)

        # find two entries surrounding target_time
        before = None
        after = None
        for entry in self.formatted_entries[1:]:
            if entry.type != EntrieEnum.SGV:
                continue
            
            if entry.date <= target_time:
                before = entry
                break
            
            after = entry

        if before and after:
            # interpolate linearly
            total_delta = (after.date - before.date).total_seconds()
            if total_delta == 0:
                past_glucose = before.glucose
            else:
                ratio = (target_time - before.date).total_seconds() / total_delta
                past_glucose = before.glucose + ratio * (after.glucose - before.glucose)
        elif before:  
            past_glucose = before.glucose
        elif after:   
            past_glucose = after.glucose
        else:
            return 0
        
        return round(first.glucose - past_glucose)

    def is_old_data(self, json, max_time, logging_enabled=False):
        """Check if the glucose data is older than acceptable threshold.
        
        Args:
            json: JSON data with sysTime field
            max_time: Maximum acceptable age in milliseconds
            logging_enabled: Whether to log data age
            
        Returns:
            bool: True if data is too old
        """
        created_at_str = json.get('sysTime')

        if created_at_str is None:
            raise ValueError("No 'sysTime' timestamp found in the JSON data.")

        created_at = datetime.datetime.fromisoformat(created_at_str.replace('Z', '+00:00'))

        current_time = datetime.datetime.now(datetime.timezone.utc)

        time_difference_ms = (current_time - created_at).total_seconds() * 1000

        time_difference_sec = time_difference_ms / 1000
        minutes = int(time_difference_sec // 60)
        seconds = int(time_difference_sec % 60)

        if logging_enabled:
            logging.info(f"The data is {minutes:02d}:{seconds:02d} old.")

        return time_difference_ms > max_time


    def unblock_bluetooth(self):
        """Unblock Bluetooth on Linux systems for LED matrix communication."""
        try:
            logging.info("Attempting to unblock Bluetooth...")
            subprocess.run(['sudo', 'rfkill', 'unblock', 'bluetooth'], check=True, text=True, capture_output=True)
            logging.info(f"Bluetooth unblocked successfully.")
        except subprocess.CalledProcessError as e:
            logging.error(f"Failed to unblock Bluetooth: {e.stderr}")

    def calculate_time_difference(self):
        """Calculate time difference between now and latest glucose reading.
        
        Returns:
            int: Time difference in minutes
        """
        current_time = datetime.datetime.now()
        time_difference = current_time - self.formatted_entries[0].date
        minutes_difference = time_difference.total_seconds() // 60
        return int(minutes_difference)

    def get_treatments_x_values(self):
        """Calculate X coordinates for treatment markers on the timeline.
        
        Returns:
            tuple: Three lists (bolus_values, carbs_values, exercise_values)
        """
        if not self.formatted_entries:
            logging.warning("No glucose entries available.")
            return [], [], []

        newer_entry_time = self.formatted_entries[0].date
        older_entry_time = self.formatted_entries[-1].date

        entry_dates = {entry: idx for idx, entry in enumerate(self.pixels_time)}

        bolus_values = []
        carbs_values = []
        basal_values = []

        for treatment in self.formatted_treatments:
            # Skip treatments outside the time window
            treatment_end_time = (treatment.date + datetime.timedelta(minutes=treatment.amount) 
                                if treatment.type == TreatmentEnum.EXERCISE else treatment.date)
            
            if ((treatment.type == TreatmentEnum.EXERCISE and 
                (treatment_end_time < older_entry_time or treatment.date > newer_entry_time)) or
                (treatment.type != TreatmentEnum.EXERCISE and 
                (treatment.date < older_entry_time or treatment.date > newer_entry_time))):
                continue
                
            closest_date = self._find_closest_date(treatment.date, self.pixels_time)
            
            if closest_date is None:
                continue
                
            x_value = entry_dates[closest_date]
                
            if treatment.type == TreatmentEnum.BOLUS:
                bolus_values.append((x_value, treatment.amount, treatment.type))
                
            elif treatment.type == TreatmentEnum.CARBS:
                carbs_values.append((x_value, treatment.amount, treatment.type))
        
        for basal in self.formatted_basal:
            if basal.date < older_entry_time or basal.date > newer_entry_time:
                continue
            closest_date = self._find_closest_date(basal.date, self.pixels_time)
            if closest_date is None:
                continue
            x_value = entry_dates[closest_date]
            basal_values.append((x_value, basal.amount, basal.type))
        
        return bolus_values, carbs_values, basal_values

    def _find_closest_date(self, target_date, date_list):
        """Find the closest date in a sorted list using binary search.
        
        Args:
            target_date: Date to find the closest match for
            date_list: Sorted list of datetime objects
            
        Returns:
            datetime: Closest date from the list, or None if empty
        """
        idx = self._find_closest_date_index(target_date, date_list)
        return date_list[idx] if idx is not None else None


    def _find_closest_date_index(self, target_date, date_list) -> int:
        """Find the index of the closest date in a sorted list using binary search.
        
        Always returns a valid index (0 to len(date_list)-1).
        """
        if not date_list:
            raise ValueError("date_list must not be empty")

        date_list = date_list[::-1]
        if target_date <= date_list[0]:
            return 0
        if target_date >= date_list[-1]:
            return len(date_list) - 1

        left, right = 0, len(date_list) - 1
        while left <= right:
            mid = (left + right) // 2
            if date_list[mid] == target_date:
                return mid
            if date_list[mid] < target_date:
                left = mid + 1
            else:
                right = mid - 1

        before = date_list[left - 1]
        after = date_list[left]
        return left - 1 if abs(target_date - before) <= abs(after - target_date) else left

    def insert_iob_item_from_json(self):
        """Insert latest IOB sample (with timestamp) into self.iob_list (newest first)."""
        iob_value = self.json_iob.get("iob", {}).get("iob", None)

        current_time = datetime.datetime.now()
        amount = float(iob_value) if iob_value is not None else 0.0
        # Prevent duplicate timestamp inserts (same minute)
        if not self.iob_list or abs((current_time - self.iob_list[0].date).total_seconds()) >= 30:
            self.iob_list.insert(0, IobItem(current_time, round(amount, 3)))
            
    def delete_outdated_iob_items(self):
        """Remove IOB samples older than the oldest pixel time."""
        if not self.iob_list:
            return

        oldest_pixel_time = self.pixels_time[-1]
        delta = datetime.timedelta(minutes=self.PIXEL_INTERVAL)

        while self.iob_list and self.iob_list[-1].date < oldest_pixel_time - delta:
            self.iob_list.pop()

    def get_interpolated_iob_series(self) -> List[IobItem]:
        """Return matrix_size IobItems (newest first) at PIXEL_INTERVAL spacing.
        Only interpolate between collected samples in self.iob_list.
        Do NOT extrapolate further into the past than the oldest stored sample.
        Older pixels beyond memory are filled with 0.0.
        """
        if not self.iob_list:
            now = datetime.datetime.now()
            return [IobItem(now - datetime.timedelta(minutes=i * self.PIXEL_INTERVAL), 0.0)
                    for i in range(self.matrix_size)]

        # Sort samples oldest -> newest
        samples = sorted(self.iob_list, key=lambda x: x.date)
        oldest_time = samples[0].date
        newest_time = samples[-1].date
        newest_value = float(samples[-1].amount)

        # Pre-extract for faster search
        sample_times = [s.date for s in samples]
        sample_vals = [float(s.amount) for s in samples]

        def interpolate(target: datetime.datetime) -> float:
            # Clamp to newest (should only occur for offset 0)
            if target >= newest_time:
                return newest_value
            # Outside (older) than memory: caller guards; return 0.0 if called
            if target < oldest_time:
                return 0.0
            # Binary search position
            idx = bisect.bisect_left(sample_times, target)
            if idx == 0:
                return sample_vals[0]
            if idx >= len(sample_times):
                return sample_vals[-1]
            left_t, right_t = sample_times[idx - 1], sample_times[idx]
            left_v, right_v = sample_vals[idx - 1], sample_vals[idx]
            span = (right_t - left_t).total_seconds()
            if span <= 0:
                return left_v
            ratio = (target - left_t).total_seconds() / span
            return left_v + ratio * (right_v - left_v)

        series: List[IobItem] = []
        for offset in range(self.matrix_size):
            t = newest_time - datetime.timedelta(minutes=offset * self.PIXEL_INTERVAL)
            if t < oldest_time:
                val = 0.0
            else:
                val = interpolate(t)
            series.append(IobItem(t, round(val, 3)))

        return series  # index 0 newest

    def _set_pixels_time(self):
        """Set the pixel time array based on current time and matrix size."""
        self.pixels_time = [datetime.datetime.now() - datetime.timedelta(minutes=i * self.PIXEL_INTERVAL) for i in range(self.matrix_size)]

if __name__ == "__main__":
    import signal
    import sys

    # systemd stops the service with SIGTERM; turn it into SystemExit so the
    # Bluetooth link is released instead of being left open in BlueZ.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    display = GlucoseMatrixDisplay()
    try:
        display.run_command_in_loop()
    finally:
        if display.matrix_client is not None:
            display.matrix_client.close()
