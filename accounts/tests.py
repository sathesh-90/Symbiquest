from django.core.cache import cache
from django.test import TestCase, override_settings
from django.urls import reverse

from assistant.models import ChatSession

from .models import AuditLog, User
from .permissions import can_administer, can_edit_profile

PW = "pw-123456789-long"


class RoleRuleTests(TestCase):
    """The who-can-change-whom matrix in accounts/permissions.py."""

    def setUp(self):
        self.root = User.objects.create_superuser("root", "root@example.com", PW)
        self.admin = User.objects.create_user("admin", "admin@example.com", PW, role=User.Role.ADMIN)
        self.admin2 = User.objects.create_user("admin2", "admin2@example.com", PW, role=User.Role.ADMIN)
        self.staff = User.objects.create_user("staff", "staff@example.com", PW, role=User.Role.STAFF)
        self.staff2 = User.objects.create_user("staff2", "staff2@example.com", PW, role=User.Role.STAFF)
        self.user = User.objects.create_user("user", "user@example.com", PW)

    def test_role_hierarchy(self):
        self.assertTrue(self.staff.is_support_staff)
        self.assertFalse(self.staff.is_admin_role)
        self.assertTrue(self.admin.is_support_staff and self.admin.is_admin_role)
        self.assertFalse(self.user.is_support_staff)

    def test_edit_profile_matrix(self):
        self.assertTrue(can_edit_profile(self.staff, self.user))
        self.assertFalse(can_edit_profile(self.staff, self.staff2))
        self.assertFalse(can_edit_profile(self.staff, self.admin))
        self.assertTrue(can_edit_profile(self.admin, self.staff))
        self.assertTrue(can_edit_profile(self.admin, self.admin2))
        self.assertFalse(can_edit_profile(self.admin, self.root))  # only superusers edit superusers
        self.assertTrue(can_edit_profile(self.root, self.admin))
        self.assertFalse(can_edit_profile(self.user, self.user))
        self.assertFalse(can_edit_profile(self.admin, self.admin))  # own details via profile page

    def test_administer_matrix(self):
        self.assertFalse(can_administer(self.staff, self.user))
        self.assertTrue(can_administer(self.admin, self.user))
        self.assertTrue(can_administer(self.admin, self.admin2))
        self.assertFalse(can_administer(self.admin, self.admin))  # can't demote/lock out yourself
        self.assertFalse(can_administer(self.admin, self.root))
        self.assertTrue(can_administer(self.root, self.admin))


class UserManagementViewTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_user("admin", "admin@example.com", PW, role=User.Role.ADMIN)
        self.staff = User.objects.create_user("staff", "staff@example.com", PW, role=User.Role.STAFF)
        self.user = User.objects.create_user("parent", "parent@example.com", PW)
        self.session = ChatSession.objects.create(user=self.user, title="Secret question")

    def post(self, name, target, data=None):
        return self.client.post(reverse(name, args=[target.pk]), data or {})

    def test_normal_users_cannot_open_directory(self):
        self.client.force_login(self.user)
        self.assertEqual(self.client.get(reverse("accounts:manage-users")).status_code, 403)
        self.assertEqual(self.client.get(reverse("accounts:manage-user", args=[self.staff.pk])).status_code, 403)

    def test_staff_can_search_and_edit_normal_user(self):
        self.client.force_login(self.staff)
        response = self.client.get(reverse("accounts:manage-users"), {"q": "parent"})
        self.assertContains(response, "parent@example.com")
        self.assertNotContains(response, "admin@example.com")
        self.post("accounts:manage-user-edit", self.user,
                  {"username": "parent2", "first_name": "P", "last_name": "Q", "email": "p2@example.com"})
        self.user.refresh_from_db()
        self.assertEqual(self.user.username, "parent2")
        entry = AuditLog.objects.get(action="user.edit")
        self.assertEqual(entry.actor, self.staff)
        self.assertEqual(entry.details["username"], {"from": "parent", "to": "parent2"})

    def test_staff_cannot_edit_staff_or_admins(self):
        self.client.force_login(self.staff)
        data = {"username": "hacked", "first_name": "", "last_name": "", "email": "h@example.com"}
        self.assertEqual(self.post("accounts:manage-user-edit", self.admin, data).status_code, 403)
        self.admin.refresh_from_db()
        self.assertEqual(self.admin.username, "admin")

    def test_staff_cannot_use_admin_actions(self):
        self.client.force_login(self.staff)
        self.assertEqual(self.post("accounts:manage-user-role", self.user, {"role": "admin"}).status_code, 403)
        self.assertEqual(self.post("accounts:manage-user-toggle", self.user).status_code, 403)
        self.assertEqual(self.post("accounts:manage-user-delete", self.user, {"confirm_username": "parent"}).status_code, 403)
        self.assertEqual(self.client.get(reverse("accounts:manage-conversation", args=[self.session.pk])).status_code, 403)
        self.assertEqual(self.client.get(reverse("accounts:audit-log")).status_code, 403)
        self.user.refresh_from_db()
        self.assertEqual(self.user.role, User.Role.USER)

    def test_staff_sees_conversation_counts_but_not_content(self):
        self.client.force_login(self.staff)
        response = self.client.get(reverse("accounts:manage-user", args=[self.user.pk]))
        self.assertNotContains(response, "Secret question")

    def test_admin_changes_role_and_it_is_audited(self):
        self.client.force_login(self.admin)
        self.post("accounts:manage-user-role", self.user, {"role": "staff"})
        self.user.refresh_from_db()
        self.assertEqual(self.user.role, User.Role.STAFF)
        self.assertTrue(AuditLog.objects.filter(action="user.role", target_user=self.user).exists())

    def test_admin_detail_page_shows_admin_controls_staff_page_does_not(self):
        self.client.force_login(self.admin)
        page = self.client.get(reverse("accounts:manage-user", args=[self.user.pk]))
        for text in ("Set a new password", "Deactivate account", "Danger zone", "Save changes", "Secret question"):
            self.assertContains(page, text)
        self.client.force_login(self.staff)
        page = self.client.get(reverse("accounts:manage-user", args=[self.user.pk]))
        self.assertContains(page, "Save changes")
        self.assertNotContains(page, "Danger zone")

    def test_admin_cannot_change_own_role(self):
        self.client.force_login(self.admin)
        self.assertEqual(self.post("accounts:manage-user-role", self.admin, {"role": "user"}).status_code, 403)

    def test_deactivated_user_cannot_sign_in(self):
        self.client.force_login(self.admin)
        self.post("accounts:manage-user-toggle", self.user)
        self.user.refresh_from_db()
        self.assertFalse(self.user.is_active)
        self.client.logout()
        self.assertFalse(self.client.login(username="parent", password=PW))

    def test_admin_sets_password(self):
        self.client.force_login(self.admin)
        new = "brand-new-secret-77"
        self.post("accounts:manage-user-password", self.user, {"new_password1": new, "new_password2": new})
        self.client.logout()
        self.assertTrue(self.client.login(username="parent", password=new))

    def test_delete_requires_typed_username(self):
        self.client.force_login(self.admin)
        self.post("accounts:manage-user-delete", self.user, {"confirm_username": "wrong"})
        self.assertTrue(User.objects.filter(pk=self.user.pk).exists())
        self.post("accounts:manage-user-delete", self.user, {"confirm_username": "parent"})
        self.assertFalse(User.objects.filter(pk=self.user.pk).exists())
        self.assertEqual(AuditLog.objects.get(action="user.delete").target_name, "parent")

    def test_admin_reads_transcript_and_view_is_audited(self):
        self.client.force_login(self.admin)
        response = self.client.get(reverse("accounts:manage-conversation", args=[self.session.pk]))
        self.assertContains(response, "Secret question")
        self.assertTrue(AuditLog.objects.filter(action="conversation.view").exists())
        self.assertEqual(self.client.get(reverse("accounts:audit-log")).status_code, 200)


class AccountTests(TestCase):
    def setUp(self):
        cache.clear()
        self.user = User.objects.create_user("parent", "Parent@Example.com", "correct-horse-battery")

    def test_email_normalised(self):
        self.assertEqual(self.user.email, "parent@example.com")

    @override_settings(LOGIN_FAILURE_LIMIT=3)
    def test_lockout_after_repeated_failures(self):
        url = reverse("accounts:login")
        for _ in range(3):
            self.client.post(url, {"username": "parent", "password": "wrong"})
        response = self.client.post(url, {"username": "parent", "password": "correct-horse-battery"})
        self.assertEqual(response.status_code, 429)
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_register_and_login_redirects_to_chat(self):
        response = self.client.post(reverse("accounts:register"), {
            "username": "newbie", "email": "new@example.com", "first_name": "N", "last_name": "B",
            "password1": "a-long-unique-pass-42", "password2": "a-long-unique-pass-42",
        })
        self.assertRedirects(response, reverse("assistant:chat"))

    def test_password_minimum_is_eight_characters(self):
        def register(username, password):
            return self.client.post(reverse("accounts:register"), {
                "username": username, "email": f"{username}@example.com", "first_name": "", "last_name": "",
                "password1": password, "password2": password,
            })

        self.assertEqual(register("seven", "Qz7#mKp").status_code, 200)  # 7 chars: form shown again with error
        self.assertFalse(User.objects.filter(username="seven").exists())
        self.assertRedirects(register("eight", "Qz7#mKp2"), reverse("assistant:chat"))  # exactly 8: accepted

    def test_superuser_is_admin_role(self):
        admin = User.objects.create_superuser("root", "root@example.com", "pw-123456789")
        self.assertEqual(admin.role, User.Role.ADMIN)
        self.assertTrue(admin.is_admin_role)

    def test_health_probe_accepts_internal_host_but_other_pages_do_not(self):
        self.assertEqual(self.client.get("/health/", HTTP_HOST="10.214.3.7:10000").status_code, 200)
        self.assertEqual(self.client.get("/", HTTP_HOST="10.214.3.7:10000").status_code, 400)

    def test_pages_render(self):
        for name in ("landing", "accounts:login", "accounts:register"):
            with self.subTest(name=name):
                self.assertEqual(self.client.get(reverse(name)).status_code, 200)
        self.client.force_login(self.user)
        self.assertEqual(self.client.get(reverse("accounts:profile")).status_code, 200)
