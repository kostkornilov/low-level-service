from flask import Blueprint, request, jsonify
from datetime import datetime
import json
import os 

api_blueprint = Blueprint('api', __name__)
DB_FILE = "detection_data.txt"


@api_blueprint.post('/status')
def update_st():
    try:
        status = request.get_json()
        if not status:
            return jsonify({"error": "no content"}), 400
        with open(DB_FILE, 'w') as f:
            json.dump(status, f) 
        return jsonify({"message": "Status updated successfully"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
@api_blueprint.get('/status')
def return_st():
    try:
        if not os.path.exists(DB_FILE):
            return jsonify({"error": "no data"}), 404
        with open(DB_FILE, 'r') as f:
            status = json.load(f)
        if not status:
            return jsonify({"error": "no content"}), 400
        return jsonify({"content": status}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_blueprint.get('/health')
def health():
    return {"status": "ok"}, 200