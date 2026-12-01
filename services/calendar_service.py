import requests
from datetime import datetime, timedelta
import pytz
from typing import Optional, List, Tuple, Dict, Any

def _parse_ics_dt(value: str, params: str, ist):
    """Parse an ICS DTSTART/DTEND value. Returns (datetime_in_IST, is_all_day)."""
    import pytz as _pytz
    value = value.strip()
    if "VALUE=DATE" in params.upper() or (len(value) == 8 and value.isdigit()):
        d = datetime.strptime(value[:8], "%Y%m%d")
        return ist.localize(d), True
    if value.endswith("Z"):
        return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=_pytz.utc).astimezone(ist), False
    naive = datetime.strptime(value[:15], "%Y%m%dT%H%M%S")
    tz = ist
    for part in params.split(";"):
        if part.upper().startswith("TZID="):
            try:
                tz = _pytz.timezone(part.split("=", 1)[1].strip('"'))
            except Exception:
                tz = ist
    # localize() (not replace(tzinfo=...)) so the UTC offset is correct (+05:30, not +05:53)
    return tz.localize(naive).astimezone(ist), False


def fetch_calendar_busy_periods(ics_url: str) -> Optional[List[Tuple[datetime, datetime]]]:
    """
    READ-ONLY: download an ICS calendar and return busy periods (IST).

    Returns None if the calendar could not be read; callers must then treat that person as
    NOT available (never book over a calendar we could not check).
    Handles all-day events (leave / out of office) and repeating events (RRULE + EXDATE).
    """
    from dateutil.rrule import rrulestr
    ist = pytz.timezone("Asia/Kolkata")
    url = (ics_url or "").strip()
    if url.lower().startswith("webcal://"):
        url = "https://" + url[len("webcal://"):]
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        ics_data = resp.text
    except Exception as e:
        print(f"[calendar] Could not read calendar {url[:60]}...: {e}")
        return None
    if "BEGIN:VCALENDAR" not in ics_data:
        print(f"[calendar] Not a calendar (ICS) link: {url[:60]}...")
        return None

    # unfold continuation lines
    lines: List[str] = []
    for raw in ics_data.splitlines():
        if raw.startswith((" ", "\t")) and lines:
            lines[-1] += raw[1:]
        else:
            lines.append(raw.rstrip("\r"))

    events, ev = [], None
    for line in lines:
        if line == "BEGIN:VEVENT":
            ev = {"exdates": []}
        elif line == "END:VEVENT":
            if ev and ev.get("start"):
                events.append(ev)
            ev = None
        elif ev is not None and ":" in line:
            key, value = line.split(":", 1)
            name, _, params = key.partition(";")
            name = name.upper()
            if name in ("DTSTART", "DTEND"):
                ev[name] = (value, params)
                ev["start" if name == "DTSTART" else "end"] = True
            elif name == "RRULE":
                ev["rrule"] = value
            elif name == "EXDATE":
                for v in value.split(","):
                    ev["exdates"].append((v, params))
            elif name == "STATUS":
                ev["status"] = value.upper()
            elif name == "TRANSP":
                ev["transp"] = value.upper()

    now = datetime.now(ist)
    window_start, window_end = now - timedelta(days=1), now + timedelta(days=45)
    busy: List[Tuple[datetime, datetime]] = []
    for e in events:
        try:
            if e.get("status") == "CANCELLED" or e.get("transp") == "TRANSPARENT":
                continue  # cancelled, or marked "free" in the calendar
            start, all_day = _parse_ics_dt(*e["DTSTART"], ist)
            if "DTEND" in e:
                end, _ = _parse_ics_dt(*e["DTEND"], ist)
            else:
                end = start + (timedelta(days=1) if all_day else timedelta(minutes=30))
            duration = max(end - start, timedelta(minutes=1))
            if e.get("rrule"):
                ex = set()
                for v, prm in e["exdates"]:
                    try:
                        ex.add(_parse_ics_dt(v, prm, ist)[0])
                    except Exception:
                        pass
                rule = rrulestr(e["rrule"], dtstart=start)
                for occ in rule.between(window_start - duration, window_end, inc=True):
                    if occ not in ex:
                        busy.append((occ, occ + duration))
            elif end >= window_start and start <= window_end:
                busy.append((start, end))
        except Exception as ex:
            print(f"[calendar] Skipping unreadable calendar event: {ex}")
    return busy


def is_slot_busy(slot_start: datetime, slot_end: datetime, busy_list: List[Tuple[datetime, datetime]]) -> bool:
    """
    Check if a time slot overlaps with any busy period
    
    Args:
        slot_start: Start time of the slot
        slot_end: End time of the slot
        busy_list: List of (start, end) tuples for busy periods
        
    Returns:
        True if slot is busy, False otherwise
    """
    for b_start, b_end in busy_list:
        # Check for overlap: slot_start < b_end and slot_end > b_start
        if slot_start < b_end and slot_end > b_start:
            return True
    return False


def working_days_in_next(calendar_days: int) -> int:
    """How many Monday-Friday days fall in the next `calendar_days` days (today included)."""
    ist = pytz.timezone("Asia/Kolkata")
    d = datetime.now(ist)
    return sum(1 for i in range(calendar_days) if (d + timedelta(days=i)).weekday() < 5)


def get_group_free_slots(calendar_links: List[str], days: int = 5, stats: Optional[Dict[str, int]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """
    Get free time slots for a group of people (team)
    
    Args:
        calendar_links: List of ICS calendar URLs
        days: Number of working days to check (default 5)
        
    Returns:
        Dictionary with dates as keys and list of free slots as values
        Format: {
            "Monday 30-Dec-2025": [
                {"start": "08:00 AM", "end": "08:30 AM", "slot_id": "..."},
                ...
            ]
        }
    """
    ist = pytz.timezone("Asia/Kolkata")
    
    # Fetch busy periods for each calendar
    all_busy_periods = {}
    for link in calendar_links:
        periods = fetch_calendar_busy_periods(link)
        if periods is None:
            continue  # calendar could not be read -> this person is not offered as available
        all_busy_periods[link] = periods
    if stats is not None:
        stats["calendars"] = len(calendar_links)
        stats["unreadable"] = len(calendar_links) - len(all_busy_periods)
    if not all_busy_periods:
        return {}
    
    # Get next N working days
    def next_working_days(n: int) -> List[datetime]:
        d = datetime.now(ist)
        days_list = []
        while len(days_list) < n:
            if d.weekday() < 5:  # Monday=0, Friday=4
                days_list.append(d.replace(hour=0, minute=0, second=0, microsecond=0))
            d += timedelta(days=1)
        return days_list
    
    workdays = next_working_days(days)
    result = {}
    now = datetime.now(ist)
    
    # Check each day
    for day in workdays:
        day_key = day.strftime("%A %d-%b-%Y")
        free_slots = []
        
        start_of_day = day.replace(hour=8, minute=0)
        end_of_day = day.replace(hour=18, minute=0)
        
        # If today, start from 5 hours from current time (rounded to next 30 min)
        if day.date() == now.date():
            # Calculate 5 hours from now
            five_hours_from_now = now + timedelta(hours=5)
            
            # Round up to next 30-minute slot
            if five_hours_from_now.minute < 30:
                start_time = five_hours_from_now.replace(minute=30, second=0, microsecond=0)
            else:
                start_time = (five_hours_from_now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
            
            # Also ensure we don't show past times - if 5 hours from now is in the past, use current time rounded up
            current_rounded = now
            if current_rounded.minute < 30:
                current_rounded = current_rounded.replace(minute=30, second=0, microsecond=0)
            else:
                current_rounded = (current_rounded + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
            
            # Use the later of: start_of_day, current_rounded, or start_time (5 hours from now)
            cursor = max(start_of_day, current_rounded, start_time)
        else:
            cursor = start_of_day
        
        while cursor < end_of_day:
            slot_end = cursor + timedelta(minutes=30)
            
            # Check if at least one interviewer is free in this slot
            # Slot is shown if ANY interviewer is available (not all busy)
            all_busy = True
            for link, busy_list in all_busy_periods.items():
                # Get busy periods for this day
                day_busy = [
                    (b_start, b_end) for (b_start, b_end) in busy_list
                    if b_start.date() == day.date() or (b_start.date() < day.date() and b_end.date() >= day.date())
                ]
                
                if not is_slot_busy(cursor, slot_end, day_busy):
                    all_busy = False
                    break
            
            # If not all busy, slot is free
            if not all_busy:
                slot_id = f"{day.strftime('%Y%m%d')}_{cursor.strftime('%H%M')}_{slot_end.strftime('%H%M')}"
                free_slots.append({
                    "start": cursor.strftime("%I:%M %p"),
                    "end": slot_end.strftime("%I:%M %p"),
                    "start_datetime": cursor.isoformat(),
                    "end_datetime": slot_end.isoformat(),
                    "slot_id": slot_id
                })
            
            cursor = slot_end
        
        # Only add days that have free slots
        if free_slots:
            result[day_key] = free_slots
    
    return result


def find_free_team_members_at_time(
    team_members: List[Dict[str, Any]], 
    selected_datetime: datetime,
    duration_minutes: int = 30
) -> List[Dict[str, Any]]:
    """
    Find team members who are free at the selected time
    
    Args:
        team_members: List of team members with calendar_link
        selected_datetime: The selected interview datetime in IST
        duration_minutes: Duration of the interview in minutes
        
    Returns:
        List of free team members
    """
    ist = pytz.timezone("Asia/Kolkata")
    slot_end = selected_datetime + timedelta(minutes=duration_minutes)
    
    free_members = []
    
    for member in team_members:
        calendar_link = member.get("calendar_link", "")
        if not calendar_link:
            continue
        
        # Fetch busy periods for this member
        busy_periods = fetch_calendar_busy_periods(calendar_link)
        if busy_periods is None:
            continue  # unreadable calendar -> never auto-assign this person
        
        # Check if member is free during the selected slot
        is_busy = is_slot_busy(selected_datetime, slot_end, busy_periods)
        
        if not is_busy:
            free_members.append(member)
    
    return free_members


def create_calendar_invite(
    meeting_link: str,
    start_datetime: datetime,
    end_datetime: datetime,
    summary: str,
    description: str,
    organizer_email: str,
    attendee_emails: List[str],
    uid: Optional[str] = None,
    method: str = "REQUEST",
    sequence: int = 0,
) -> str:
    """
    Create ICS calendar invite content
    
    Returns:
        ICS file content as string
    """
    # Convert to UTC for ICS format
    utc = pytz.utc
    start_utc = start_datetime.astimezone(utc)
    end_utc = end_datetime.astimezone(utc)
    
    start_str = start_utc.strftime("%Y%m%dT%H%M%SZ")
    end_str = end_utc.strftime("%Y%m%dT%H%M%SZ")
    
    import uuid
    # A fixed UID per booking lets a later METHOD:CANCEL remove exactly this event from calendars
    uid = uid or f"{uuid.uuid4()}@prism"
    method = (method or "REQUEST").upper()
    status_line = "STATUS:CANCELLED" if method == "CANCEL" else "STATUS:CONFIRMED"
    
    attendees_lines = "\n".join([f"ATTENDEE:mailto:{email}" for email in attendee_emails])
    
    ics = f"""BEGIN:VCALENDAR
VERSION:2.0
CALSCALE:GREGORIAN
METHOD:{method}
BEGIN:VEVENT
DTSTART:{start_str}
DTEND:{end_str}
DTSTAMP:{datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")}
SEQUENCE:{int(sequence)}
{status_line}
SUMMARY:{summary}
UID:{uid}
DESCRIPTION:{description}
LOCATION:{meeting_link}
ORGANIZER:mailto:{organizer_email}
{attendees_lines}
END:VEVENT
END:VCALENDAR
"""
    return ics

