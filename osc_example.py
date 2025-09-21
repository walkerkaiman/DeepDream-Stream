#!/usr/bin/env python3
"""
Example OSC Control Script for DeepDream Stream

This script demonstrates how to control DeepDream Stream via OSC messages.
Run this while DeepDream Stream is running to see the effects.
"""

import time
import math
from pythonosc import udp_client

def main():
    # Create OSC client
    client = udp_client.SimpleUDPClient("127.0.0.1", 8000)
    
    print("DeepDream Stream OSC Control Example")
    print("Make sure DeepDream Stream is running...")
    
    try:
        # Reset the dream state
        print("1. Resetting dream state...")
        client.send_message("/dream/reset")
        time.sleep(2)
        
        # Set some initial parameters
        print("2. Setting initial parameters...")
        client.send_message("/dream/octaves", 4)
        client.send_message("/dream/step_size", 0.02)
        client.send_message("/dream/iterations", 15)
        client.send_message("/dream/layers", "mixed3", "mixed4")
        time.sleep(1)
        
        # Animate intensity
        print("3. Animating intensity...")
        for i in range(20):
            intensity = 1.0 + 0.5 * math.sin(i * 0.3)
            client.send_message("/dream/intensity", intensity)
            print(f"   Intensity: {intensity:.2f}")
            time.sleep(0.5)
        
        # Animate blend factor
        print("4. Animating blend factor...")
        for i in range(15):
            blend = 0.3 + 0.4 * math.sin(i * 0.4)
            client.send_message("/dream/blend_factor", blend)
            print(f"   Blend Factor: {blend:.2f}")
            time.sleep(0.3)
        
        # Change layers dynamically
        print("5. Changing layers...")
        layer_sets = [
            ["mixed2"],
            ["mixed3", "mixed4"],
            ["mixed5"],
            ["mixed3", "mixed5", "mixed7"],
            ["mixed4"]
        ]
        
        for layers in layer_sets:
            print(f"   Setting layers to: {layers}")
            client.send_message("/dream/layers", *layers)
            time.sleep(3)
        
        # Take a snapshot
        print("6. Taking snapshot...")
        client.send_message("/dream/snapshot")
        time.sleep(1)
        
        # Request system status
        print("7. Requesting system status...")
        client.send_message("/system/status")
        time.sleep(1)
        
        # Save configuration
        print("8. Saving configuration...")
        client.send_message("/system/config/save")
        
        print("\nOSC control example completed!")
        print("Check DeepDream Stream for the effects and saved snapshot.")
        
    except KeyboardInterrupt:
        print("\nExample interrupted by user.")
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure DeepDream Stream is running and OSC is enabled.")

if __name__ == "__main__":
    main()
