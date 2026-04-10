from mailcap import lookup

import numpy as np

gamma = 0.75
alpha = 0.9

# defining the states
location_to_state = {
    'A': 0,
    'B': 1,
    'C': 2,
    'D': 3,
    'E': 4,
    'F': 5,
    'G': 6,
    'H': 7,
    'I': 8,
    'J': 9,
    'K': 10,
    'L': 11
}

# defining the actions
actions = [0,1,2,3,4,5,6,7,8,9,10,11]

# defining the rewards
R = np.array([[0,1,0,0,0,0,0,0,0,0,0,0],
              [1,0,1,0,0,1,0,0,0,0,0,0],
              [0,1,0,0,0,0,1,0,0,0,0,0],
              [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
              [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
              [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
              [0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0],
              [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1],
              [0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
              [0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0],
              [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1],
              [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0]
              ])

def q_learning_algorithm():
    Q = np.array(np.zeros([12, 12]))

    for i in range(1000):
        current_state = np.random.randint(0, 12)
        playable_actions = []
        for j in range(12):
            if R[current_state, j] > 0:
                playable_actions.append(j)
        next_state = np.random.choice(playable_actions)
        TD = R[current_state, next_state] + gamma * Q[next_state, np.argmax(Q[next_state,])] - Q[
            current_state, next_state]
        Q[current_state, next_state] += alpha * TD
    return Q







state_to_location = {
    state: location for location, state in location_to_state.items()
}

def route(starting_location, ending_location):
    route = [starting_location]
    next_location = starting_location
    while next_location != ending_location:
        # in the row corresponding to the current location, find in Q the column with the maximum value
        starting_state = location_to_state[starting_location]
        next_state = np.argmax(Q[starting_state,])
        next_location = state_to_location[next_state]
        route.append(next_location)
        starting_location = next_location
    return route

end_location = 'G'
end_state = location_to_state[end_location]
saved_R = R[end_state, end_state]
R[end_state, end_state] = 1000
Q = q_learning_algorithm()
print(Q.astype(int))

print('Route:')
print(route('E', end_location))
R[end_state, end_state] = saved_R

end_location = 'H'
end_state = location_to_state[end_location]
saved_R = R[end_state, end_state]
R[end_state, end_state] = 1000
Q = q_learning_algorithm()
print(Q.astype(int))
print('Route:')
print(route('B', end_location))
R[end_state, end_state] = saved_R