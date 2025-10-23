docker run --rm \
	-v $(pwd)/userCode/:/workspace/team_code/ \
	--network=bridge \
	--name carla-client-instance-${USER} \
	-p 8812:8812 \
	-p 9812:9812 \
	-it carla-client \
	/bin/bash 
