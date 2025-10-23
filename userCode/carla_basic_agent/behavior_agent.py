# Copyright (c) # Copyright (c) 2018-2020 CVC.
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.


""" This module implements an agent that roams around a track following random
waypoints and avoiding other vehicles. The agent also responds to traffic lights,
traffic signs, and has different possible configurations. """

import numpy as np
import carla 
import math
from basic_agent import BasicAgent
from local_planner import RoadOption
from behavior_types import Cautious, Aggressive, Normal
from shapely.geometry import Polygon

from misc import get_speed, positive, get_trafficlight_trigger_location, custom_distance, custom_distance_not_norm


class BehaviorAgent(BasicAgent):
    """
    BehaviorAgent implements an agent that navigates scenes to reach a given
    target destination, by computing the shortest possible path to it.
    This agent can correctly follow traffic signs, speed limitations,
    traffic lights, while also taking into account nearby vehicles. Lane changing
    decisions can be taken by analyzing the surrounding environment such as tailgating avoidance.
    Adding to these are possible behaviors, the agent can also keep safety distance
    from a car in front of it by tracking the instantaneous time to collision
    and keeping it in a certain range. Finally, different sets of behaviors
    are encoded in the agent, from cautious to a more aggressive ones.
    """

    def __init__(self, vehicle, behavior='normal', opt_dict={}, map_inst=None, grp_inst=None):
        """
        Constructor method.

            :param vehicle: actor to apply to local planner logic onto
            :param behavior: type of agent to apply
        """

        super().__init__(vehicle, opt_dict=opt_dict, map_inst=map_inst, grp_inst=grp_inst)
        self._look_ahead_steps = 0

        # Vehicle information
        self._speed = 0
        self._speed_limit = 0
        self._c_distance1 = 0 # distanza con il front del veicolo da sorpassare (caso una macchina)
        self._direction = None
        self._incoming_direction = None
        self._incoming_waypoint = None
        self._min_speed = 5
        self._behavior = None
        self._control= carla.VehicleControl()
        self._sampling_resolution = 4.5
        self._overtake = False # True indica che puoi sorpassare
        self._cross_line = False # False indica che siamo ritornati a destra dopo il sorpasso
        self._stop = False # True quando incontri un segnale di stop
        self._target_car = None # Macchina opposta da attendere prima di effettuare il sorpasso
        self._ego_wpt_pre_overtake = None # waypoint del nostro veicolo prima di effettuare il sorpasso
        self._opposite_direction = None # Direzione dei veicoli sulle corsie opposte
        self._calculate_distance = True # True se ti serve salvare la distanza tra noi e l'auto da sorpassare (caso una macchina)
        self._overtake_custom = False # True quando efffettui il sorpasso per il caso una macchina
        self._overtake_bicycle = False # True se puoi sorpassare le bici
 
        

        # Parameters for agent behavior
        if behavior == 'cautious':
            self._behavior = Cautious()

        elif behavior == 'normal':
            self._behavior = Normal()

        elif behavior == 'aggressive':
            self._behavior = Aggressive()

    def _update_information(self):
        """
        This method updates the information regarding the ego
        vehicle based on the surrounding world.
        """
        self._speed = get_speed(self._vehicle)
        self._speed_limit = self._vehicle.get_speed_limit()
        target_speed = min([
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
        self._local_planner.set_speed(target_speed - target_speed/2.5)
        
        self._direction = self._local_planner.target_road_option
        if self._direction is None and not self._overtake:
            self._direction = RoadOption.LANEFOLLOW

        self._look_ahead_steps = int((self._speed_limit) / 10)

        self._incoming_waypoint, self._incoming_direction = self._local_planner.get_incoming_waypoint_and_direction(
            steps=self._look_ahead_steps)
        if self._incoming_direction is None and not self._overtake:
            self._incoming_direction = RoadOption.LANEFOLLOW

    def traffic_light_manager(self):
        """
        This method is in charge of behaviors for red lights.
        """
        actor_list = self._world.get_actors()
        lights_list = actor_list.filter("*traffic_light*")
        affected, _ = self._affected_by_traffic_light(lights_list)

        return affected


    def collision_and_car_avoid_manager(self, waypoint, dis = 50):
        """
        This module is in charge of warning in case of a collision
        and managing possible tailgating chances.

            :param location: current location of the agent
            :param waypoint: current waypoint of the agent
            :return vehicle_state: True if there is a vehicle nearby, False if not
            :return vehicle: nearby vehicle
            :return distance: distance to nearby vehicle
        """

        if self._direction == RoadOption.CHANGELANELEFT:
            vehicle_state, vehicle, distance, target_list = self._vehicle_obstacle_detected( None, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 2), lane_offset=-1, type_obstacle = 'vehicle', opposite_direction=self._opposite_direction)
        elif self._direction == RoadOption.CHANGELANERIGHT:
            vehicle_state, vehicle, distance, target_list= self._vehicle_obstacle_detected(
                None, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 2), lane_offset=1, type_obstacle = 'vehicle', opposite_direction=self._opposite_direction)
        else:
            vehicle_state, vehicle, distance, target_list = self._vehicle_obstacle_detected(
                None, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 4), type_obstacle = 'vehicle', opposite_direction=self._opposite_direction)

        return vehicle_state, vehicle, distance, target_list
        

    def pedestrian_avoid_manager(self, waypoint):
        """
        This module is in charge of warning in case of a collision
        with any pedestrian.

            :param location: current location of the agent
            :param waypoint: current waypoint of the agent
            :return walker_state: True if there is a walker nearby, False if not
            :return walker: nearby walker
            :return distance: distance to nearby walker
        """
  
        if self._direction == RoadOption.CHANGELANELEFT:
            walker_state, walker, distance, _ = self._vehicle_obstacle_detected(None, max(
                self._behavior.min_proximity_threshold, self._speed_limit / 2), lane_offset=-1, type_obstacle = 'walker')
        elif self._direction == RoadOption.CHANGELANERIGHT:
            walker_state, walker, distance, _ = self._vehicle_obstacle_detected(None, max(
                self._behavior.min_proximity_threshold, self._speed_limit / 2), lane_offset=1, type_obstacle = 'walker')
        else:
            walker_state, walker, distance, _ = self._vehicle_obstacle_detected(None, max(
                self._behavior.min_proximity_threshold, self._speed_limit / 3), type_obstacle = 'walker')

        return walker_state, walker, distance

    
    def car_following_manager(self, vehicle, distance, debug=False):
        """
        Module in charge of car-following behaviors when there's
        someone in front of us.

            :param vehicle: car to follow
            :param distance: distance from vehicle
            :param debug: boolean for debugging
            :return self._control: carla.Vehiclecontrol
        """
        if str(vehicle.type_id) in ["vehicle.diamondback.century", "vehicle.bh.crossbike", "vehicle.gazelle.omafiets"] :
            threshold = 1.8
        else:
            threshold = 2 
            
        vehicle_speed = get_speed(vehicle)
        delta_v = max(1, (self._speed - vehicle_speed) / 3.6)
        ttc = distance / delta_v if delta_v != 0 else distance / np.nextafter(0., 1.)
        # Under safety time distance, slow down.
        if self._behavior.safety_time > ttc > 0.0:
            
            target_speed = min([
                positive(vehicle_speed - self._behavior.speed_decrease),
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed)
            self._control= self._local_planner.run_step(debug=debug)

        # Actual safety distance area, try to follow the speed of the vehicle in front.
        elif threshold * self._behavior.safety_time > ttc >= self._behavior.safety_time:
            
            target_speed = min([
                max(self._min_speed, vehicle_speed),
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed)
            self._control= self._local_planner.run_step(debug=debug)

        # Normal behavior.
        else:
            target_speed = min([
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed)
            self._control= self._local_planner.run_step(debug=debug)

        return self._control


    def run_step(self, debug=False):
        """
        Execute one step of navigation.

            :param debug: boolean for debugging
            :return self._control: carla.Vehiclecontrol
        """
        ahead = 0 
        behind = 0
        c_distance = 0
        next_ego_wp_dir= RoadOption.STRAIGHT
        ego_vehicle_loc = self._vehicle.get_location()
        ego_vehicle_wp = self._map.get_waypoint(ego_vehicle_loc)

        next_ego_wp = ego_vehicle_wp.next(6)
        next_ego_wp = next_ego_wp[0]

        n_ego_wp = ego_vehicle_wp.next(4)
        n_ego_wp = n_ego_wp[0]
        
        ego_yaw = ego_vehicle_wp.transform.rotation.yaw
        
        # utilizziamo l'ego_yaw per stabilire la direzione futura del nostro veicolo
        if ego_yaw - 90 < n_ego_wp.transform.rotation.yaw < ego_yaw - 20:
            next_ego_wp_dir = RoadOption.LEFT
        elif ego_yaw + 20 < n_ego_wp.transform.rotation.yaw < ego_yaw + 90:
            next_ego_wp_dir = RoadOption.RIGHT
        else:
            next_ego_wp_dir = RoadOption.STRAIGHT
        
        n_ego_location_x = round(next_ego_wp.transform.location.x)
        n_ego_location_y = round(next_ego_wp.transform.location.y)
        ego_location_x = round(ego_vehicle_wp.transform.location.x)
        ego_location_y = round(ego_vehicle_wp.transform.location.y)

        # direzione dei veicoli opposti
        if n_ego_location_x < ego_location_x:
            self._opposite_direction = "x"
        elif n_ego_location_x > ego_location_x:
            self._opposite_direction = "-x"
        elif n_ego_location_y < ego_location_y:
            self._opposite_direction = "y"
        elif n_ego_location_y > ego_location_y:
            self._opposite_direction = "-y"

        ego_transform = self._vehicle.get_transform()
        ego_forward_vector = ego_transform.get_forward_vector()
        ego_extent = self._vehicle.bounding_box.extent.x
        # calcoliamo il front del nostro veicolo
        ego_front_transform = ego_transform
        ego_front_transform.location += carla.Location(
            x=ego_extent * ego_forward_vector.x,
            y=ego_extent * ego_forward_vector.y,
        )

        ego_wpt = self._map.get_waypoint(self._vehicle.get_location())
        ego_yaw = round(ego_transform.rotation.yaw)

        self._update_information()
        
        #if self._behavior.tailgate_counter > 0:
            #self._behavior.tailgate_counter -= 1


        # Red lights and stops behavior
        if self.traffic_light_manager():
            
            return self.emergency_stop()
        
        # Pedestrian avoidance behaviors
        walker_state, walker, _ = self.pedestrian_avoid_manager(ego_vehicle_wp)
        
        if walker_state:
            self._overtake = False
            if custom_distance(self._vehicle, walker) < 8:
                return self.emergency_stop()
        
        # Gestione oggetti statici
        prop_state, prop_other_state, prop_list, cone_list_other_lane= self._static_obstacles_manager(static_element='static.prop.*', static_max_distance=30)
        prop_l2 =[] 

        if prop_state:
            first_warning = prop_list[0][0]
            first_warning_transform = first_warning.get_transform()
            # stabiliamo se l'oggetto si trova davanti la macchina
            if self._opposite_direction == '-y':
                ahead = first_warning_transform.location.y
                behind = ego_front_transform.location.y
            elif self._opposite_direction == "y":
                behind = first_warning_transform.location.y 
                ahead = ego_front_transform.location.y
            elif self._opposite_direction == "x":
                behind = first_warning_transform.location.x
                ahead = ego_front_transform.location.x
            elif self._opposite_direction == "-x":
                behind = ego_front_transform.location.x
                ahead = first_warning_transform.location.x 
 
            if not self._overtake and ahead > behind:
                if (get_speed(self._vehicle) / 3.6) > 0 and custom_distance(self._vehicle,first_warning)<10 and not "static.prop.dirtdebris" in str(first_warning.type_id):
                    return self.emergency_stop()

                #sorpasso degli oggetti statici
                if ((get_speed(self._vehicle) / 3.6) == 0) and not n_ego_wp.is_junction and not "static.prop.dirtdebris" in str(first_warning.type_id):
                    self._ego_wpt_pre_overtake = self._map.get_waypoint(self._vehicle.get_location()) 
                    for prop in prop_list:
                        prop_l2.append(prop[0]) 
                    self.new_overtake(ego_vehicle_wp, first_warning, target_list = prop_l2)
                    
                    return self._control
        
        # se i coni nella corsia opposta restringono la carreggiata mi sposto a destra     
        if prop_other_state:
            offset=0.02 # valore dello spostamento a destra del nostro veicolo
            for i in cone_list_other_lane:
                current_location = self._vehicle.get_location()
                if self._opposite_direction == "-x":
                    new_position = carla.Location(x=current_location.x, y=current_location.y + offset, z=current_location.z)
                elif self._opposite_direction == "x":
                    new_position = carla.Location(x=current_location.x, y=current_location.y - offset, z=current_location.z)
                elif self._opposite_direction == "y":
                    new_position = carla.Location(x=current_location.x + offset, y=current_location.y, z=current_location.z)
                elif self._opposite_direction == "-y":
                    new_position = carla.Location(x=current_location.x - offset, y=current_location.y, z=current_location.z)
                self._vehicle.set_location(new_position)
                
        # Car behaviors
        vehicle_state, vehicle, distance, target_list = self.collision_and_car_avoid_manager(ego_vehicle_wp)
        self._incoming_waypoint=ego_vehicle_wp.next(3)[0] 
        stop_state, _ = self.signal_avoid_manager()

        # c'è un veicolo ma non saremo in una giunzione
        if vehicle is not None and not n_ego_wp.is_junction:
            vehicle_transform = vehicle.get_transform()
            vehicle_wpt = self._map.get_waypoint(vehicle_transform.location, lane_type=carla.LaneType.Any)

            # stabiliamo le soglie per tenere in considerazione i veicoli sulla nostra corsia
            if self._incoming_waypoint.lane_id <0:
                left_thresh=-2
                right_thresh=0
            else:
                left_thresh=0
                right_thresh=2
            
            if self._opposite_direction == '-y':
                ahead = vehicle_transform.location.y
                behind = ego_front_transform.location.y
            elif self._opposite_direction == "y":
                behind = vehicle_transform.location.y 
                ahead = ego_front_transform.location.y
            elif self._opposite_direction == "x":
                behind = vehicle_transform.location.x
                ahead = ego_front_transform.location.x
            elif self._opposite_direction == "-x":
                behind = ego_front_transform.location.x
                ahead = vehicle_transform.location.x 

            # gestioni bici 
            if str(vehicle.type_id) in ["vehicle.diamondback.century", "vehicle.bh.crossbike", "vehicle.gazelle.omafiets"]:
                target_transform = vehicle.get_transform()
                target_yaw = round(target_transform.rotation.yaw)

                # dobbiamo superare la bicicletta
                if (ego_yaw - 50 <= target_yaw <= ego_yaw + 50) and ahead > behind:
                    self.new_overtake_bicycle(ego_wpt, vehicle)
                    return self._control
                
                # bici attraversa la strada e mi fermo
                elif custom_distance(self._vehicle, vehicle) < 4.25:
                    self.emergency_stop()

            # gestione dei veicoli sulla nostra corsia davanti a noi
            # se stiamo per impattarci allora emergency stop
            # se dobbiamo solo rallentare ci fermiamo dolcemente
            elif vehicle_state and (ego_wpt.is_junction or (vehicle_wpt.lane_id >= left_thresh and vehicle_wpt.lane_id <= right_thresh and  ahead > behind)) : 
                target_transform = vehicle.get_transform()
                target_yaw = round(target_transform.rotation.yaw)
                ego_yaw = round(self._vehicle.get_transform().rotation.yaw)
                c_distance = custom_distance(self._vehicle, vehicle)
                # gestiamo la frenata a seconda della velocità del veicolo davanti
                if get_speed(vehicle) > 0.3:
                    dist_brake = 10
                else:
                    dist_brake = 14 
                
                if not ego_wpt.is_junction and (c_distance <= dist_brake and c_distance >=6 and (get_speed(self._vehicle) > 0.2) and not self._overtake): 
                    self._control= self.stop(c_distance, dist_brake)
                elif (ego_wpt.is_junction and c_distance < 10)  or c_distance <6 and (get_speed(self._vehicle) > 0 and not self._overtake):
                    self.emergency_stop()
                
                
                #sorpasso auto ferme
                if not self._overtake and ego_vehicle_wp.lane_id*vehicle_wpt.lane_id > 1 and ((get_speed(self._vehicle) / 3.6) < 0.01) and not vehicle_wpt.is_junction and not n_ego_wp.is_junction:   
                    self._ego_wpt_pre_overtake = self._map.get_waypoint(self._vehicle.get_location())
                    self.new_overtake(ego_vehicle_wp, vehicle,target_list = target_list)
                    self._control = self._local_planner.run_step(debug=debug)
                    # Correzzione della sterzata del sorpasso (Se si verifica una sterzata anomala)
                    if self._control.steer > 0:
                        self._control.steer *= -1 
                    return self._control
                
                # rientro a destra dopo aver effettuato il sorpasso (caso auto singola)
                elif self._overtake and self._overtake_custom:
                    c_distance_nn=custom_distance_not_norm(vehicle, self._vehicle, self._opposite_direction, "front")
                    # rientri a destra se il nostro front ha superato la macchina a destra 
                    if self._calculate_distance:
                        self._c_distance1 = c_distance_nn
                        self._calculate_distance = False
                    if c_distance_nn * self._c_distance1 < 0:
                        self.end_overtake_custom()
                        self._calculate_distance = True    
            
        # gestione delle giunzioni
        elif next_ego_wp.is_junction:
            distance = 0
            if vehicle is not None:
                custom_front = custom_distance(self._vehicle,vehicle,"front")
                custom_rear = custom_distance(self._vehicle,vehicle)
                distance = min(custom_front, custom_rear)
            if vehicle is None or distance > 20:
                self._local_planner.set_speed(17)
                self._control= self._local_planner.run_step(debug=debug)            
           
            #gestione STOP nelle giunzioni                                           
            stop_state, _ = self.signal_avoid_manager()
            if stop_state and not self._stop:
                self._speed = get_speed(self._vehicle)
                if self._speed >0:
                    return self.emergency_stop()
                else:
                    self._stop = True
           
            #rallentare nel caso in cui nella giunzione non c'è il segnale di stop
            if self._speed > 0.02 and not self._stop:
                self.emergency_stop()
            else:
                self._stop = True

            if self._stop == True:
                vehicle_list_junction = self.ordered_vehicles(self._vehicle, 35)
                
                for vehicle in vehicle_list_junction:
                    ego_transform = self._vehicle.get_transform()
                    ego_wpt = self._map.get_waypoint(self._vehicle.get_location())
                    vehicle_transform = vehicle.get_transform()
                    vehicle_wpt = self._map.get_waypoint(vehicle.get_location())
                    # mi fermo perchè l'incrocio è impegnato da un'altra auto
                    if self._control.brake > 0 and 0.3 < get_speed(vehicle) < 1 and (vehicle.get_light_state() == carla.libcarla.VehicleLightState.LeftBlinker or vehicle.get_light_state() == carla.libcarla.VehicleLightState.RightBlinker):
                        return self.emergency_stop()
                    else:
                        vehicle_is_obstacle, vehicle_obstacle, _, _= self.collision_and_car_avoid_manager(ego_vehicle_wp, 15)
                        if vehicle_is_obstacle:
                            vehicle_obstacle_transform = vehicle_obstacle.get_transform()
                            if self._opposite_direction == '-y':
                                ahead = vehicle_obstacle_transform.location.y
                                behind = ego_front_transform.location.y
                            elif self._opposite_direction == "y":
                                behind = vehicle_obstacle_transform.location.y 
                                ahead = ego_front_transform.location.y
                            elif self._opposite_direction == "x":
                                behind = vehicle_obstacle_transform.location.x
                                ahead = ego_front_transform.location.x
                            elif self._opposite_direction == "-x":
                                behind = ego_front_transform.location.x
                                ahead = vehicle_obstacle_transform.location.x 

                            # se il veicolo opposto si sta muovendo mi fermo                           
                            if get_speed(vehicle_obstacle)> 0.3:
                                return self.emergency_stop()
                # se nessuna condizione è verificata, riparto
                return self._local_planner.run_step(debug=debug) 
                
        # Normal behavior
        else:
            target_speed = min([
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed - target_speed/2.5)
            self._control= self._local_planner.run_step(debug=debug)

       #reset flags quando ho finito il sorpasso
        if self._overtake == True:
            ego_wpt_overtake = self._map.get_waypoint(self._vehicle.get_location())

            if ego_wpt_overtake.lane_id != self._ego_wpt_pre_overtake.lane_id and not self._cross_line:
                self._cross_line = True


            if self._cross_line == True and ego_wpt_overtake.lane_id == self._ego_wpt_pre_overtake.lane_id:
                self._overtake = False
                self._cross_line = False
                

        self._stop = False
        self._overtake_bicycle = False

        return self._control


    def bb_to_polygon(self,bounding_box):
        polygon = Polygon([(bounding_box.location.x - bounding_box.extent.x, bounding_box.location.y - bounding_box.extent.y),
                        (bounding_box.location.x + bounding_box.extent.x, bounding_box.location.y - bounding_box.extent.y),
                        (bounding_box.location.x + bounding_box.extent.x, bounding_box.location.y + bounding_box.extent.y),
                        (bounding_box.location.x - bounding_box.extent.x, bounding_box.location.y + bounding_box.extent.y)])
        return polygon

    
    # gestione della frenata dolce
    def stop(self,distance, dist_brake):
        if(distance<dist_brake and distance>8 ):
            self._control.throttle = 0.0
            self._control.brake = 0.15
            self._control.hand_brake = False
        elif(distance <= 8 and distance > 6):
            self._control.throttle = 0.0
            self._control.brake = 0.3
            self._control.hand_brake = False

        return self._control


    def emergency_stop(self):
        """
        Overwrites the throttle a brake values of a self._controlto perform an emergency stop.
        The steering is kept the same to avoid going out of the lane when stopping during turns

            :param speed (carl.Vehiclecontrol): self._controlto be modified
        """
        self._control.throttle = 0.0
        self._control.brake =  self._max_brake
        self._control.hand_brake = False
        return self._control


    # calcolo dinamico del sorpasso
    def new_overtake(self, ego_wpt, vehicle_to_overtake, target_list = None):
        
        d_change1 = 2 
        d_change2 = 2

        distance_from_first = custom_distance(self._vehicle, vehicle_to_overtake)

        # distanza da percorrere sull'altra corsia
        d_other = self.overtake_distance(target_list)

        # calcolo delle ipotenuse per calcolare la distanza totale di sorpasso
        hyp_d_change1 = math.hypot(distance_from_first, ego_wpt.lane_width)
        hyp_d_change2 = math.hypot(d_change2, ego_wpt.lane_width)
        # calcolo ipotenusa per spostarci sulla corsia di sorpasso
        hypotenuse = math.hypot(d_change1, ego_wpt.lane_width)
        
        diff_hipo = self._calculate_distance_hipo(ego_wpt, hypotenuse, hyp_d_change1)
        return_dx = distance_from_first + d_other + 2 
        d_other = d_other + diff_hipo
        
        total_distance = hyp_d_change1 + d_other + hyp_d_change2
        
        v_0 = (get_speed(self._vehicle))/3.6

        #accelerazione ottenuta online dalla scheda tecnica del veicolo 
        a = 5.15 * math.cos(math.radians(3 * self._vehicle.get_transform().rotation.pitch))

        # moto uniformemente accellerato usato per calcolare il tempo che il nostro veicolo impiega per effettuare il sorpasso
        overtake_time = (-2 * v_0 + math.sqrt(4 * v_0 ** 2 + 8 * a * total_distance)) / (2 * a)
        
        #calcola la distanza che percorrono nel nostro tempo di sorpasso le altre macchine 
        obstacle_traveled_distance = overtake_time * ((self._speed_limit)/3.6)
        # Distanza a cui devono essere i veicoli sulla corsia d sisnistra per effettuare il sorpasso 
        search_distance = total_distance + obstacle_traveled_distance

        # contiene le auto opposte a noi nella stessa strada
        list_overtake = self.ordered_vehicles_opposite(self._vehicle)
        list_distances =[] 
        # calcoliamo le distanze tra le auto opposte
        for i in range(0, len(list_overtake)-1):
            list_distances.append(abs(list_overtake[i][1] - list_overtake[i+1][1]))
        
        # CASO Nessun veicolo proveniente dalla direzione opposta e più macchine da superare 
        if len(list_overtake)==0 and len(target_list)>1: 

            overtake_path = self._generate_lane_change_path(ego_wpt, direction='left', distance_same_lane=0,distance_other_lane=d_other,lane_change_distance=hypotenuse, step_distance=2.0)

            if overtake_path:
                new_plan = self._local_planner.set_overtake_plan(overtake_path, return_dx)
                self.set_target_speed(self._speed_limit - self._speed_limit/3)
                self.set_global_plan(new_plan, clean_queue=False)
                self._overtake = True

        #CASO Nessun veicolo proveniente dalla direzione opposta e una sola macchina da superare
        elif len(list_overtake)==0 and len(target_list) == 1:  
            self._overtake = True
            offset_change_lane = 0.35
            self.overtake_custom_loc(offset_change_lane,hypotenuse)

        #CASO Un solo veicolo proveniente dalla direzione opposta e più macchine da superare 
        elif len(list_distances)==0 and len(list_overtake)>0 and len(target_list)>1: 
            actual_distance = custom_distance(self._vehicle, list_overtake[0][0], "front")
            v_1 = get_speed(list_overtake[0][0])
            t_1 = (actual_distance - total_distance - 3) / (v_1/3.6)

            if actual_distance >= search_distance and t_1 > overtake_time:
                overtake_path = self._generate_lane_change_path(ego_wpt, direction='left', distance_same_lane=0,distance_other_lane=d_other,lane_change_distance=hypotenuse, step_distance=2.0)

                if overtake_path:
                    new_plan = self._local_planner.set_overtake_plan(overtake_path, return_dx)
                    self.set_target_speed(self._speed_limit - self._speed_limit/3)
                    self.set_global_plan(new_plan, clean_queue=False)
                    self._overtake = True  
        # CASO Un solo veicolo proveniente dalla direzione opposta e una macchina da superare 
        elif len(list_distances)==0 and len(list_overtake)>0 and len(target_list) == 1:
            offset_change_lane = 0.35
            distance=list_overtake[0][1]
            v_1 = get_speed(list_overtake[0][0])
            t_1 = (distance - total_distance - 3) / (v_1/3.6)

            if distance >= search_distance + 5 and t_1 > overtake_time +5:
                self._overtake = True
                self.overtake_custom_loc(offset_change_lane,hypotenuse)
        
        # CASO più veicoli provenienti dalla direzione opposta
        # si ottiene la target car da aspettare per iniziare il sorpasso 
        else:   
            if len(target_list) == 1:
                search_distance += 5
            for distance in list_distances:
                index = 0
                self._target_car = None
                if distance >= search_distance: 
                    index = list_distances.index(distance)
                    self._target_car = list_overtake[index][0]  

                if self._target_car is not None:
                    c_distance_nn=custom_distance_not_norm(self._vehicle, self._target_car, self._opposite_direction)

                    if self._opposite_direction == "x" or self._opposite_direction == "y":
                        left_value=c_distance_nn
                        right_value=0
                    elif self._opposite_direction == "-x" or self._opposite_direction == "-y":
                        left_value=0
                        right_value=c_distance_nn
                
                    # CASO target car mi ha superato e devo sorpassare più macchine
                    if left_value <= right_value and len(target_list) > 1: 
                        car = list_overtake[index+1][0]
                        actual_distance = custom_distance(self._vehicle, car, "front")
                        v_1 = get_speed(list_overtake[index+1][0])
                        t_1 = (actual_distance - total_distance - 3) / (v_1/3.6)

                        if t_1 > overtake_time:
                            overtake_path = self._generate_lane_change_path(ego_wpt, direction='left', distance_same_lane=0,distance_other_lane=d_other,lane_change_distance=hypotenuse, step_distance=2.0)

                            if overtake_path:
                                new_plan = self._local_planner.set_overtake_plan(overtake_path, return_dx)
                                self.set_target_speed(self._speed_limit - self._speed_limit/3)
                                self.set_global_plan(new_plan, clean_queue=False)
                                self._overtake = True
                            break

                    # CASO target car mi ha superato e devo sorpassare una sola macchina 
                    elif left_value <= right_value and len(target_list) == 1:
                        offset_change_lane=0.35
                        car = list_overtake[index+1][0]
                        actual_distance = custom_distance(self._vehicle, car, "front")
                        v_1 = get_speed(list_overtake[index+1][0])
                        t_1 = (actual_distance - total_distance - 3) / (v_1/3.6)

                        if t_1 > overtake_time + 3:
                            self._overtake = True
                            self.overtake_custom_loc(offset_change_lane,hyp_d_change1)
                            break
                
    # Ci spostiamo sulla corsia di sinistra per effettuare il sorpasso di una sola macchina        
    def overtake_custom_loc(self,offset_change_lane,hyp_d_change):
        self._overtake_custom = True
        for i in range(0,int(hyp_d_change)):
            current_location = self._vehicle.get_location()
            if self._opposite_direction == "-x":
                new_position = carla.Location(x=current_location.x, y=current_location.y - offset_change_lane, z=current_location.z)
            elif self._opposite_direction == "x":
                new_position = carla.Location(x=current_location.x, y=current_location.y + offset_change_lane, z=current_location.z)
            elif self._opposite_direction == "y":
                new_position = carla.Location(x=current_location.x - offset_change_lane, y=current_location.y, z=current_location.z)
            elif self._opposite_direction == "-y":
                new_position = carla.Location(x=current_location.x + offset_change_lane, y=current_location.y, z=current_location.z)
            self._vehicle.set_location(new_position)

    # Rientriamo sulla corsia di destra al termine del sorpasso di una sola macchina
    def end_overtake_custom(self,offset_change_lane = 0.5,hyp_d_change = 2):
        self._overtake_custom = False
        for i in range(0,int(hyp_d_change)):
            current_location = self._vehicle.get_location()
            if self._opposite_direction == "-x":
                new_position = carla.Location(x=current_location.x, y=current_location.y + offset_change_lane, z=current_location.z)
            elif self._opposite_direction == "x":
                new_position = carla.Location(x=current_location.x, y=current_location.y - offset_change_lane, z=current_location.z)
            elif self._opposite_direction == "y":
                new_position = carla.Location(x=current_location.x + offset_change_lane, y=current_location.y, z=current_location.z)
            elif self._opposite_direction == "-y":
                new_position = carla.Location(x=current_location.x - offset_change_lane, y=current_location.y, z=current_location.z)
            self._vehicle.set_location(new_position)
            
    # Effettua il sorpasso delle biciclette
    def new_overtake_bicycle(self, ego_wpt, vehicle):
        
        if ego_wpt.lane_width < 3.5 and custom_distance(self._vehicle,vehicle) > 8 and custom_distance(self._vehicle,vehicle) < 12 and not self._overtake_bicycle:
            self._control = self.car_following_manager(vehicle,5)
        elif ego_wpt.lane_width < 3.5 and custom_distance(self._vehicle,vehicle) > 12 and custom_distance(self._vehicle,vehicle) < 18:
            target_speed = 30
            self._local_planner.set_speed(target_speed)
            self._control= self._local_planner.run_step()

        # sorpasso bici se sono vicino e la strada è abbastanza larga
        # oppure se sono vicino e la strada è stretta aspetto che le bici siano ferme
        elif (custom_distance(self._vehicle,vehicle) < 8 and ego_wpt.lane_width >=3.5) or (custom_distance(self._vehicle,vehicle) < 8 and ego_wpt.lane_width < 3.5 and get_speed(vehicle)<0.02):
            offset=0.02
            self._overtake_bicycle = True
            for i in range(0, 10):
                current_location = self._vehicle.get_location()
                if self._opposite_direction == "-x":
                    new_position = carla.Location(x=current_location.x, y=current_location.y - offset, z=current_location.z)
                elif self._opposite_direction == "x":
                    new_position = carla.Location(x=current_location.x, y=current_location.y + offset, z=current_location.z)
                elif self._opposite_direction == "y":
                    new_position = carla.Location(x=current_location.x - offset, y=current_location.y, z=current_location.z)
                elif self._opposite_direction == "-y":
                    new_position = carla.Location(x=current_location.x + offset, y=current_location.y, z=current_location.z)
                self._vehicle.set_location(new_position)

            target_speed = 30
            self._local_planner.set_speed(target_speed)
            self._control= self._local_planner.run_step()
                        
    # Prende tutti i veicoli fino a una certa distanza e li ordina in ordine crescente di distanza da noi
    def ordered_vehicles(self, reference, max_distance):

        vehicle_list = self._world.get_actors().filter("*vehicle*")
        
        vehicle_list = [(v, custom_distance(v, reference)) for v in vehicle_list if
                            custom_distance(v, reference) < max_distance and v.id != reference.id]

        vehicle_list.sort(key=lambda v: v[1])
        return [v[0] for v in vehicle_list]


    # prendiamo i veicoli opposti a noi ma nella stessa strada
    def ordered_vehicles_opposite(self, reference):

        vehicle_list = self._world.get_actors().filter("*vehicle*")
        reference_transform = reference.get_transform()
        reference_wp = self._map.get_waypoint(reference_transform.location, lane_type=carla.LaneType.Any)
        opposite_list =[] 

        for v in vehicle_list:
            v_transform = v.get_transform()
            v_wp = self._map.get_waypoint(v_transform.location, lane_type=carla.LaneType.Any)
            ego_wpt = self._map.get_waypoint(self._vehicle.get_location())

            if ego_wpt.lane_id >0: 
                left_value_lane = 0
                right_value_lane = v_wp.lane_id
            else:
                left_value_lane = v_wp.lane_id
                right_value_lane = 0

            if self._opposite_direction == "x":
                left_value_coord= v_transform.location.x
                right_value_coord= reference_transform.location.x
            elif self._opposite_direction == "-x":
                right_value_coord= v_transform.location.x
                left_value_coord= reference_transform.location.x
            elif self._opposite_direction == "-y":
                right_value_coord= v_transform.location.y
                left_value_coord= reference_transform.location.y
            elif self._opposite_direction == "y":
                left_value_coord= v_transform.location.y
                right_value_coord= reference_transform.location.y

            if  v.id != reference.id and (  left_value_lane >= right_value_lane and reference_wp.road_id == v_wp.road_id) and left_value_coord < right_value_coord:
                opposite_list.append((v, custom_distance(v, reference)))

        
        opposite_list.sort(key=lambda v: v[1])
        return opposite_list

    # calcolo distanza da effettuare nella corsia opposta
    def overtake_distance(self, target_list):
        
        overtake_dist = 0
        if target_list is not None:
            overtake_dist = custom_distance(target_list[-1], target_list[0])

        return overtake_dist

    # Ci restituisce gli stop che si trovano sulla stessa corsia nostra
    def signal_avoid_manager(self, max_distance=None):
        actor_list = self._world.get_actors()
        traffic_list = actor_list.filter("traffic.stop")

        if self._ignore_stop_signs:
            return (False, None)

        if not max_distance:
            max_distance = self._signal_stop_distance
    

        ego_vehicle_location = self._vehicle.get_location()
        ego_vehicle_waypoint = self._map.get_waypoint(ego_vehicle_location)

        for stop in traffic_list:

            if stop.id in self._stop_map:
                trigger_wp = self._stop_map[stop.id]
            else:
                trigger_location = get_trafficlight_trigger_location(stop)
                trigger_wp = self._map.get_waypoint(trigger_location)
                self._stop_map[stop.id] = trigger_wp

            if custom_distance(self._vehicle,stop) > max_distance:
                continue
            if trigger_wp.road_id != ego_vehicle_waypoint.road_id:
                continue
            
            ve_dir = ego_vehicle_waypoint.transform.get_forward_vector()
            wp_dir = trigger_wp.transform.get_forward_vector()
            # calcolo il verso del segnale
            dot_ve_wp = ve_dir.x * wp_dir.x + ve_dir.y * wp_dir.y + ve_dir.z * wp_dir.z
            
            # se lo stop non è rivolto verso di noi lo ignoriamo
            if dot_ve_wp < 0:
                continue

            if custom_distance(self._vehicle, stop) < max_distance:
                return (True, stop)

        return (False, None)
    
    # Ci restituisce 2 liste, una contenente gli static prop e una contenente i coni che sono a sinistra della carreggiata
    def _static_obstacles_manager(self, static_element: str = 'static.prop.*', static_max_distance=20):
        static_props = self._world.get_actors().filter(static_element)
        ego_wpt = self._map.get_waypoint(self._vehicle.get_location())
        static_props_list=[]
        cone_list_other_lane=[] 
        
        for w in static_props:
                prop_transform = w.get_transform()
                prop_wpt = self._map.get_waypoint(prop_transform.location, lane_type=carla.LaneType.Any)

                #calcolo della posizione del waypoint 
                diff = prop_wpt.transform.location - ego_wpt.transform.location
                ego_rv = ego_wpt.transform.rotation.get_right_vector()
                #Vediamo se gli static prop sono sulla nostra corsia
                dot_prod=ego_rv.x*diff.x + ego_rv.y*diff.y
                
                if custom_distance(self._vehicle,w) < static_max_distance and prop_wpt.lane_id==ego_wpt.lane_id:
                    static_props_list.append((w, custom_distance(self._vehicle, w)))
                
                #prende i coni nella lane di sinistra
                elif custom_distance(self._vehicle,w) < 30 and str(w.type_id)=="static.prop.constructioncone" and dot_prod < 0:
                    cone_list_other_lane.append((w, custom_distance(self._vehicle, w)))
        static_props_list.sort(key=lambda v: v[1])
        cone_list_other_lane.sort(key=lambda v: v[1])
        return len(static_props_list) > 0, len(cone_list_other_lane) > 0,static_props_list, cone_list_other_lane