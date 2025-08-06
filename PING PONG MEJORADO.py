import cv2
import mediapipe as mp
import numpy as np

# Inicializar MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

# Parámetros del juego
width, height = 640, 480
paddle_width, paddle_height = 10, 100
ball_radius = 10
ball_speed = [7, 7]
rebound_count = 0

# Posiciones iniciales
left_paddle_y = height // 2 - paddle_height // 2
right_paddle_y = height // 2 - paddle_height // 2
ball_pos = [width // 2, height // 2]

# Puntajes
score_left = 0
score_right = 0

# Estado del juego
game_started = False

# Captura de video
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
cap.set(cv2.CAP_PROP_FPS, 30)


def draw_start_screen(frame, pointer_pos):
    frame[:] = (20, 20, 20)
    cv2.putText(frame, "JUEGO PING PONG", (110, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255,255,255), 3, lineType=cv2.LINE_AA)
    cv2.rectangle(frame, (220, 250), (420, 320), (200, 200, 200), 2)
    cv2.putText(frame, "INICIAR JUEGO", (235, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2, lineType=cv2.LINE_AA)
    if pointer_pos:
        cv2.circle(frame, pointer_pos, 10, (0,255,0), -1)
        if 220 < pointer_pos[0] < 420 and 250 < pointer_pos[1] < 320:
            return True
    return False


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    pointer_pos = None
    left_hand_y = right_hand_y = None

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label
            cx = int(hand_landmarks.landmark[0].x * width)
            cy = int(hand_landmarks.landmark[0].y * height)
            if not game_started:
                pointer_pos = (cx, cy)
            if label == "Left":
                left_hand_y = cy - paddle_height // 2
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                          mp_drawing.DrawingSpec(color=(255, 0, 255), thickness=2, circle_radius=4),
                                          mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2))
            else:
                right_hand_y = cy - paddle_height // 2
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                          mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=4),
                                          mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2))

    if not game_started:
        start_screen = np.zeros((height, width, 3), dtype=np.uint8)
        if draw_start_screen(start_screen, pointer_pos):
            game_started = True
        cv2.imshow("Juego Ping Pong", start_screen)
        cv2.imshow("Cámara", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # Fondo suave degradado
    top_color = np.array([30, 30, 50])
    bottom_color = np.array([0, 80, 120])
    game_frame = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        ratio = y / height
        color = (1 - ratio) * top_color + ratio * bottom_color
        game_frame[y, :] = color

    if left_hand_y is not None:
        left_paddle_y = left_hand_y
    if right_hand_y is not None:
        right_paddle_y = right_hand_y

    left_paddle_y = np.clip(left_paddle_y, 0, height - paddle_height)
    right_paddle_y = np.clip(right_paddle_y, 0, height - paddle_height)

    # Movimiento de la pelota
    ball_pos[0] += ball_speed[0]
    ball_pos[1] += ball_speed[1]

    # Rebote vertical
    if ball_pos[1] <= ball_radius or ball_pos[1] >= height - ball_radius:
        ball_speed[1] *= -1

    # Colisión con paletas
    if ball_pos[0] <= paddle_width + ball_radius:
        if left_paddle_y <= ball_pos[1] <= left_paddle_y + paddle_height:
            ball_speed[0] *= -1
            rebound_count += 1
    elif ball_pos[0] >= width - paddle_width - ball_radius:
        if right_paddle_y <= ball_pos[1] <= right_paddle_y + paddle_height:
            ball_speed[0] *= -1
            rebound_count += 1

    if rebound_count >= 5:
        ball_speed[0] += 1 if ball_speed[0] > 0 else -1
        ball_speed[1] += 1 if ball_speed[1] > 0 else -1
        rebound_count = 0

    if ball_pos[0] < 0:
        score_right += 1
        ball_pos = [width // 2, height // 2]
        ball_speed = [5, 5]
    elif ball_pos[0] > width:
        score_left += 1
        ball_pos = [width // 2, height // 2]
        ball_speed = [-5, 5]

    # Paletas
    cv2.rectangle(game_frame, (0, left_paddle_y), (paddle_width, left_paddle_y + paddle_height), (255, 0, 255), -1)
    cv2.rectangle(game_frame, (width - paddle_width, right_paddle_y),
                  (width, right_paddle_y + paddle_height), (0, 0, 255), -1)

    # Pelota
    cv2.circle(game_frame, tuple(ball_pos), ball_radius, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    # Marcador
    font = cv2.FONT_HERSHEY_SIMPLEX
    for score, x in zip([score_left, score_right], [width // 4, (3 * width) // 4]):
        cv2.putText(game_frame, str(score), (x, 60), font, 2, (0, 0, 0), 6, lineType=cv2.LINE_AA)
        cv2.putText(game_frame, str(score), (x, 60), font, 2, (255, 255, 255), 2, lineType=cv2.LINE_AA)

    # Mostrar
    cv2.imshow("Juego Ping Pong", game_frame)
    cv2.imshow("Cámara", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
