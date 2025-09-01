# API_Tools.py
import requests

# The new, updated base URL
BASE_URL = "https://syncrow-stg.azurewebsites.net"

def batch_control(token, operation_type, devices_uuids, code, value):
    headers = {"accept": "*/*", "Authorization": f"Bearer {token}"}
    body = {
        "operationType": operation_type,
        "devicesUuid": devices_uuids,
        "code": code,
        "value": value
    }
    url = f"{BASE_URL}/devices/batch"
    try:
        response = requests.post(url, headers=headers, json=body)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[batch_control] Error: {e}")
        return {"error": str(e)}

def add_schedule(token, device_uuid, category_name, time, code, value, days):
    headers = {"accept": "*/*", "Authorization": f"Bearer {token}"}
    body = {
        "category": category_name,
        "time": time,
        "function": {"code": code, "value": value},
        "days": days
    }
    url = f"{BASE_URL}/schedule/{device_uuid}"
    try:
        response = requests.post(url, headers=headers, json=body)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[add_schedule] Error: {e}")
        return {"error": str(e)}

def get_device_functions(token, device_uuid):
    headers = {"accept": "*/*", "Authorization": f"Bearer {token}"}
    url = f"{BASE_URL}/devices/{device_uuid}/functions"
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[get_device_functions] Error: {e}")
        return {"error": str(e)}

def get_status(token, device_uuid):
    headers = {"accept": "*/*", "Authorization": f"Bearer {token}"}
    url = f"{BASE_URL}/devices/{device_uuid}/functions/status"
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[get_status] Error: {e}")
        return {"error": str(e)}

def get_devices_per_space(token, project_uuid, community_uuid, space_uuid):
    headers = {"accept": "*/*", "Authorization": f"Bearer {token}"}
    url = f"{BASE_URL}/projects/{project_uuid}/communities/{community_uuid}/spaces/{space_uuid}/devices"
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[get_devices_per_space] Error: {e}")
        return {"error": str(e), "statusCode": 500, "data": []}