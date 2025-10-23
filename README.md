## Autonomous Connected Vehicles
The autonomous driving project was developed within a connected city where all vehicles and smart objects are equipped with sensors and communicate with each other. In addition to this data, lidar, sonar, and in-car cameras were also used to identify obstacles and pedestrians that do not have sensors. The overtaking of both stationary and moving vehicles and obstacles, emergency stops for pedestrians, compliance with road markings and road markings, alternating between lanes closed for roadworks, and maintaining a safe distance were developed. All of this was evaluated in two different scenarios with different road and weather conditions. The project was developed by a team composed of: Camillo Graziano, Carlo Santonicola, Gaetano Parolise, MariaPia Lombardi.

## Run Project

-In the first cmd

docker run --rm --gpus '"device=0"' --net=bridge -p 6012-6013:6012-6013 --name carla_server_${USER} -d carla_leaderboard:latest /bin/bash ./CarlaUE4.sh -carla-port=6012 -RenderOffScreen

cd client_carla
./docker_run.sh

cd team_code

-In a second cmd, we take the container ID named "carla-client-instance-2024_avd_gr05" from the container list obtained from:

docker container ls

docker exec -it ID bash

cd team_code/carla_basic_agent

-Run server

python server_http.py

-In the first cmd run run_test.sh

./run_test.sh
