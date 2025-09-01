# Objects.py
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any

# A model for a device, used to pass structured device info to the LLM
class Device(BaseModel):
    uuid: str
    product_type: str
    name: str
    category_name: str
    spaces: List[Dict[str, Any]]
    subspace: Optional[Dict[str, Any]]
    tag: Optional[str]

# Pydantic model for the Intent Detection tool
class Intent(BaseModel):
    """
    Classify the user's command, identify the target device, and extract the original command.
    """
    user_message: str = Field(..., description="The original user command or phrase for this specific action.")
    device_uuid: Optional[str] = Field(None, description="The unique identifier (uuid) of the device mentioned in the user's command. Must be an exact match from the 'AVAILABLE DEVICES' list.")
    Intent: Literal["control", "query", "schedule", "ambiguous", "high_risk", "conversation"] = Field(..., description="The classified intent of the user's command.")
    reason: Optional[str] = Field(None, description="If the intent is 'ambiguous', provide a clear reason why. For example, 'Device TV not found' or 'Location is not specific enough'.")

# Pydantic model for the Device Control tool
class DeviceFunction(BaseModel):
    """
    Represents a specific function call to control a device.
    """
    device_uuid: str = Field(..., description="The UUID of the device to be controlled.")
    code: str = Field(..., description="The command code for the device function (e.g., 'switch_led', 'brightness_set').")
    value: Any = Field(..., description="The value to set for the command code. The data type must match the API requirements (e.g., boolean, integer, string).")
    status: Literal["Success", "Failure"] = Field(..., description="Set to 'Success' if the command can be confidently translated, otherwise 'Failure'.")
    failure_reason: Optional[str] = Field(None, description="If status is 'Failure', explain why (e.g., 'User command is unclear', 'Value is out of range').")

# Pydantic model for the Device Scheduling tool
class DeviceSchedule(BaseModel):
    """
    Represents a command to schedule a device action.
    """
    device_uuid: str = Field(..., description="The UUID of the device to be scheduled.")
    code: str = Field(..., description="The command code for the device function (e.g., 'switch_led').")
    value: Any = Field(..., description="The value to set for the command code.")
    time: str = Field(..., description="The time for the schedule in HH:MM format (24-hour clock).")
    days: List[Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]] = Field(..., description="A list of days of the week for the schedule to run.")
    status: Literal["Success", "Failure"] = Field(..., description="Set to 'Success' if the schedule can be created, otherwise 'Failure'.")
    failure_reason: Optional[str] = Field(None, description="If status is 'Failure', explain the reason.")

# --- Not used in tool calls, but good practice to have ---
class DeviceUsageRecord(BaseModel):
    pass