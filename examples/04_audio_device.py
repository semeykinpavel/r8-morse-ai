"""Choose a receiver sound card with --list and --device ID."""

from _capture import main

if __name__ == "__main__":
    main(device_required=True)
