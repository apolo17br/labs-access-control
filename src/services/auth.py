'''
create_user(data), authenticate(email, password)

hash_password(pw), check_password(pw, hash_)

generate_token(kind, user_id, ttl), verify_token(kind, token)

start_session(user), end_session()

(opcional) send_verification_email(user), send_reset_email(user)
'''