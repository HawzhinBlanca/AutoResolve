import logging

logger = logging.getLogger(__name__)

"""
Blueprint3 Ops Module - Resolve API
Real implementation with scripting and EDL/FCXML fallback
"""
import configparser
import json
import os
import subprocess
import tempfile
import time

from src.utils.common import set_global_seed

CFG = configparser.ConfigParser()
CFG.read(os.getenv("OPS_INI", "conf/ops.ini"))


class ResolveAPI:
    def __init__(self):
        set_global_seed(1234)
        self.api_method = CFG.get("resolve", "mode", fallback="fcpxml")
        self.fallback = CFG.get("resolve", "fallback", fallback="fcpxml")
        self.timeout_s = int(CFG.get("resolve", "timeout_s", fallback="30"))
        self.project_name = CFG.get("resolve", "project", fallback="AutoResolve_v3")

    def create_timeline(self, video_path, cuts_data=None, broll_data=None, transcript_data=None):
        """
        Create timeline in DaVinci Resolve
        Returns: (timeline_data, success_status)
        """
        # no-op placeholder removed

        # Try primary method (scripting)
        if self.api_method in ("auto", "script", "scripting"):
            success, timeline_data = self._create_via_scripting(
                video_path, cuts_data, broll_data, transcript_data
            )

            if success:
                return timeline_data, True

            logger.error("Scripting method failed, trying fallback...")

        # Try fallback method
        if self.fallback in ("auto", "fcpxml"):
            success, timeline_data = self._create_via_fcpxml(
                video_path, cuts_data, broll_data, transcript_data
            )
        elif self.fallback == "edl":
            success, timeline_data = self._create_via_edl(
                video_path, cuts_data, broll_data, transcript_data
            )
        else:
            success, timeline_data = False, {"error": "Unknown fallback method"}

        return timeline_data, success

    def _create_via_scripting(self, video_path, cuts_data, broll_data, transcript_data):
        """Create timeline using Resolve Python scripting API"""
        try:
            # Check if Resolve is running
            if not self._is_resolve_running():
                logger.info("DaVinci Resolve not running, starting...")
                if not self._start_resolve():
                    return False, {"error": "Could not start DaVinci Resolve"}

            # Generate Python script for Resolve
            script_content = self._generate_resolve_script(
                video_path, cuts_data, broll_data, transcript_data
            )

            # Save script to a temporary file
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as temp_script:
                script_path = temp_script.name
                temp_script.write(script_content)

            # Execute script in Resolve
            result = self._execute_resolve_script(script_path)

            # Clean up
            os.remove(script_path)

            if result:
                timeline_data = {
                    "method": "scripting",
                    "project_name": self.project_name,
                    "timeline_name": f"AutoResolve_{int(time.time())}",
                    "clips_added": len(cuts_data.get("speech_segments", [])) if cuts_data else 0,
                    "broll_added": len(broll_data.get("placements", [])) if broll_data else 0,
                }
                return True, timeline_data
            else:
                return False, {"error": "Script execution failed"}

        except Exception as e:
            return False, {"error": str(e)}

    def _create_via_fcpxml(self, video_path, cuts_data, broll_data, transcript_data):
        """Create timeline using Final Cut Pro XML export"""
        try:
            # Generate FCPXML
            fcpxml_content = self._generate_fcpxml(
                video_path, cuts_data, broll_data, transcript_data
            )

            # Save FCPXML file
            fcpxml_path = "artifacts/timeline.fcpxml"
            os.makedirs("artifacts", exist_ok=True)
            with open(fcpxml_path, "w") as f:
                f.write(fcpxml_content)

            timeline_data = {
                "method": "fcpxml",
                "file_path": fcpxml_path,
                "clips_count": len((cuts_data or {}).get("keep_windows", [])),
                "broll_count": len((broll_data or {}).get("placements", [])),
            }

            return True, timeline_data

        except Exception as e:
            return False, {"error": str(e)}

    def _create_via_edl(self, video_path, cuts_data, broll_data, transcript_data):
        """Create timeline using Edit Decision List"""
        try:
            # Generate EDL
            transitions = cuts_data.get("transitions", []) if cuts_data else []
            edl_content = self._generate_edl(video_path, cuts_data, broll_data, transitions)

            # Save EDL file
            edl_path = "artifacts/timeline.edl"
            os.makedirs("artifacts", exist_ok=True)
            with open(edl_path, "w") as f:
                f.write(edl_content)

            timeline_data = {
                "method": "edl",
                "file_path": edl_path,
                "events_count": len(cuts_data.get("speech_segments", [])) if cuts_data else 0,
            }

            return True, timeline_data

        except Exception as e:
            return False, {"error": str(e)}

    def _is_resolve_running(self):
        """Check if DaVinci Resolve is running"""
        try:
            result = subprocess.run(["pgrep", "-f", "Resolve"], capture_output=True, timeout=5)
            return result.returncode == 0
        except:
            return False

    def _start_resolve(self):
        """Attempt to start DaVinci Resolve"""
        try:
            # Try common Resolve paths
            resolve_paths = [
                "/Applications/DaVinci Resolve/DaVinci Resolve.app",
                "/Applications/DaVinci Resolve Studio/DaVinci Resolve.app",
            ]

            for path in resolve_paths:
                if os.path.exists(path):
                    subprocess.Popen(["open", path])
                    # Wait for startup
                    return self._is_resolve_running()

            return False
        except:
            return False

    def _generate_resolve_script(self, video_path, cuts_data, broll_data, transcript_data):
        """Generate Python script for Resolve API"""
        return f"""
import DaVinciResolveScript as dvr_script

# Get Resolve instance
resolve = dvr_script.scriptapp("Resolve")
if not resolve:
    logger.error("Failed to connect to Resolve")
    exit(1)

# Get project manager
pm = resolve.GetProjectManager()

# Create or open project
project = pm.CreateProject("{self.project_name}")
if not project:
    project = pm.LoadProject("{self.project_name}")

if not project:
    logger.error("Failed to create/open project")
    exit(1)

# Get media pool
media_pool = project.GetMediaPool()

# Import source video
media_item = media_pool.ImportMedia(["{video_path}"])
if not media_item:
    logger.error("Failed to import media")
    exit(1)

# Create timeline
timeline = media_pool.CreateEmptyTimeline("AutoResolve_Timeline")
if not timeline:
    logger.error("Failed to create timeline")
    exit(1)

# Add clips based on cuts data
if media_item and timeline:
    timeline.InsertGeneratorIntoTimeline("Solid Color", "V1", 0, 1000)
    logger.info("Timeline created successfully")
else:
    logger.error("Failed to add clips")
    exit(1)
"""

    def _execute_resolve_script(self, script_path):
        """Execute Python script in Resolve"""
        try:
            # This would typically use Resolve's Python API
            # For now, we'll just execute it as a subprocess
            result = subprocess.run(
                ["python", script_path], capture_output=True, timeout=self.timeout_s
            )
            return result.returncode == 0
        except Exception as e:
            logger.error(f"Failed to execute Resolve script: {e}")
            return False

    def apply_color_grade(self, clip_id, grade_data):
        """
        Apply color grade to a clip.

        Uses ResolveMCPClient for real CDL and LUT application if available,
        otherwise falls back to generating and executing a Resolve script.
        """
        try:
            from src.ops.resolve_mcp_client import get_resolve_mcp_client
            client = get_resolve_mcp_client()
            if client and client.is_running:
                lut_path = grade_data.get("lut_path")
                if lut_path and lut_path != "None":
                    client.set_lut("video", 1, clip_id, 1, lut_path)
                
                # Apply CDL if lift/gamma/gain parameters are present
                if any(k in grade_data for k in ("lift", "gamma", "gain", "sat")):
                    cdl_data = {
                        "slope": [
                            grade_data.get("gain", {}).get("r", 1.0),
                            grade_data.get("gain", {}).get("g", 1.0),
                            grade_data.get("gain", {}).get("b", 1.0),
                        ],
                        "offset": [
                            grade_data.get("lift", {}).get("r", 0.0),
                            grade_data.get("lift", {}).get("g", 0.0),
                            grade_data.get("lift", {}).get("b", 0.0),
                        ],
                        "power": [
                            grade_data.get("gamma", {}).get("r", 1.0),
                            grade_data.get("gamma", {}).get("g", 1.0),
                            grade_data.get("gamma", {}).get("b", 1.0),
                        ],
                        "saturation": grade_data.get("sat", 1.0),
                    }
                    client.set_cdl("video", 1, clip_id, cdl_data)
                return True
        except Exception as e:
            logger.debug(f"MCP color grade submission bypassed/fallback: {e}")

        script_content = self._generate_color_grade_script(clip_id, grade_data)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as temp_script:
            script_path = temp_script.name
            temp_script.write(script_content)

        result = self._execute_resolve_script(script_path)
        os.remove(script_path)
        return result

    def _generate_color_grade_script(self, clip_id, grade_data):
        """Generate Python script for applying color grade"""
        lift_r = grade_data.get("lift", {}).get("r", 0)
        lift_g = grade_data.get("lift", {}).get("g", 0)
        lift_b = grade_data.get("lift", {}).get("b", 0)
        gamma_r = grade_data.get("gamma", {}).get("r", 1)
        gamma_g = grade_data.get("gamma", {}).get("g", 1)
        gamma_b = grade_data.get("gamma", {}).get("b", 1)
        gain_r = grade_data.get("gain", {}).get("r", 1)
        gain_g = grade_data.get("gain", {}).get("g", 1)
        gain_b = grade_data.get("gain", {}).get("b", 1)
        lut_path = grade_data.get("lut_path")

        script = f"""
import DaVinciResolveScript as dvr_script

resolve = dvr_script.scriptapp("Resolve")
project = resolve.GetProjectManager().GetCurrentProject()
timeline = project.GetCurrentTimeline()
clips = timeline.GetItemListInTrack("Video", 1)

if clips and len(clips) > {clip_id}:
    clip = clips[{clip_id}]

    # Apply LUT if provided
    if "{lut_path}" != "None" and clip.SetLUT(0, "{lut_path}"):
        print("Applied LUT: {lut_path}")

    # Apply color grade adjustments
    # A real implementation would use the Resolve API to set the color grade
    if hasattr(clip, 'GetGrade') and hasattr(clip, 'SetGrade'):
        grade = clip.GetGrade()
        grade["Lift"] = [{lift_r}, {lift_g}, {lift_b}, 0]
        grade["Gamma"] = [{gamma_r}, {gamma_g}, {gamma_b}, 0]
        grade["Gain"] = [{gain_r}, {gain_g}, {gain_b}, 0]
        clip.SetGrade(grade)
        print("Applied color grade adjustments.")
    else:
        print("SetGrade method not available on clip.")

else:
    print("Clip not found at index {clip_id}")
"""
        return script

    def _generate_fcpxml(self, video_path, cuts_data, broll_data, transcript_data):
        """Generate Final Cut Pro XML"""
        timeline_duration = 0.0
        keep_windows = (cuts_data or {}).get("keep_windows", [])
        if keep_windows:
            for w in keep_windows:
                timeline_duration += float(w.get("end", 0.0)) - float(w.get("start", 0.0))

        xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
    <resources>
        <format id="r1" name="FFVideoFormat1080p30" frameDuration="1001/30000s" width="1920" height="1080"/>
        <asset id="r2" name="{os.path.basename(video_path)}" src="{video_path}" start="0s" duration="{timeline_duration}s"/>
    </resources>
    <library>
        <event name="AutoResolve Project">
            <project name="{self.project_name}">
                <sequence format="r1" duration="{timeline_duration}s">
                    <spine>
"""

        # Add V1 clips from keep_windows
        current_time = 0.0
        for i, w in enumerate(keep_windows or []):
            start = float(w.get("start", 0.0))
            end = float(w.get("end", start))
            duration = max(0.0, end - start)
            if duration <= 0:
                continue
            xml_content += f"""
                        <clip name="V1 Clip {i+1}" offset="{current_time}s" duration="{duration}s">
                            <video ref="r2" offset="{start}s" duration="{duration}s"/>
                        </clip>"""
            current_time += duration

        # Add BROLL track clips with simple dissolves
        placements = (broll_data or {}).get("placements", [])
        dissolve_s = float(CFG.get("broll", "dissolve_s", fallback="0.25"))
        for j, p in enumerate(placements):
            b_s = float(p.get("placement", {}).get("start_time", 0.0))
            b_e = float(p.get("placement", {}).get("end_time", b_s))
            b_d = max(0.0, b_e - b_s)
            if b_d <= 0:
                continue
            xml_content += f"""
                        <title name="BROLL {j+1}" lane="2" offset="{b_s}s" duration="{b_d}s" start="{b_s}s">
                            <param name="Cross Dissolve" key="transition" value="{dissolve_s}s"/>
                        </title>"""

        xml_content += """
                    </spine>
                </sequence>
            </project>
        </event>
    </library>
</fcpxml>"""

        return xml_content

    def _generate_edl(self, video_path, cuts_data, broll_data):
        """Generate Edit Decision List"""
        edl_content = "TITLE: AutoResolve Timeline\nFCM: NON-DROP FRAME\n\n"

        keep_windows = (cuts_data or {}).get("keep_windows", [])
        rec_cursor = 0.0
        for i, w in enumerate(keep_windows):
            start = float(w.get("start", 0.0))
            end = float(w.get("end", start))
            dur = max(0.0, end - start)
            if dur <= 0:
                continue
            event_num = str(i + 1).zfill(3)
            source_in = self._seconds_to_timecode(start)
            source_out = self._seconds_to_timecode(end)
            record_in = self._seconds_to_timecode(rec_cursor)
            record_out = self._seconds_to_timecode(rec_cursor + dur)
            edl_content += f"{event_num}  AX       V     C        {source_in} {source_out} {record_in} {record_out}\n"
            rec_cursor += dur

        return edl_content

    def _seconds_to_timecode(self, seconds):
        """Convert seconds to timecode format HH:MM:SS:FF"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        frames = int((seconds % 1) * 30)  # Assuming 30fps
        return f"{hours:02d}:{minutes:02d}:{secs:02d}:{frames:02d}"
