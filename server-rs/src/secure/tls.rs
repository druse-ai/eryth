//! TLS for secure mode (docs/secure-channel.md, Wire details): TLS 1.3 only, both sides known by the fingerprint of
//! their key, no session outlives its connection. The cryptography is rustls with aws-lc-rs.

use super::store::{fingerprint, Allowed, Identity};
use rcgen::{CertificateParams, DnType, IsCa, KeyPair, PublicKeyData, SignatureAlgorithm, PKCS_ECDSA_P256_SHA256};
use rustls::client::danger::HandshakeSignatureValid;
use rustls::pki_types::{CertificateDer, PrivatePkcs8KeyDer, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::server::{NoServerSessionStorage, ParsedCertificate};
use rustls::{CertificateError, DigitallySignedStruct, DistinguishedName, Error, ServerConfig, SignatureScheme};
use std::sync::Arc;

/// DER of a P-256 SubjectPublicKeyInfo up to its uncompressed point (04, x, y)
const P256_SPKI: [u8; 26] = [
    0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce,
    0x3d, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
];

/// The certificate's public key (DER SubjectPublicKeyInfo), if it can be read.
pub fn public_key(cert: &CertificateDer<'_>) -> Option<Vec<u8>> {
    Some(ParsedCertificate::try_from(cert).ok()?.subject_public_key_info().as_ref().to_vec())
}

fn params(name: &str) -> Result<CertificateParams, String> {
    let mut p = CertificateParams::new(vec![name.to_string()]).map_err(|e| e.to_string())?;
    p.distinguished_name.push(DnType::CommonName, name);
    p.is_ca = IsCa::ExplicitNoCa;
    // the keys are what counts, and they are pinned: no date after which a pairing stops working by itself
    p.not_before = rcgen::date_time_ymd(2000, 1, 1);
    p.not_after = rcgen::date_time_ymd(9999, 12, 31);
    Ok(p)
}

/// A new server key and its self-signed certificate.
pub fn new_identity() -> Result<(Vec<u8>, Vec<u8>), String> {
    let key = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).map_err(|e| e.to_string())?;
    let cert = params("eryth")?.self_signed(&key).map_err(|e| e.to_string())?;
    Ok((key.serialize_der(), cert.der().to_vec()))
}

/// A P-256 public key somebody else holds the private part of.
pub struct ClientKey {
    pub spki: Vec<u8>,
}

impl ClientKey {
    /// From DER SubjectPublicKeyInfo: a P-256 key as an uncompressed point on the curve.
    pub fn parse(spki: &[u8]) -> Option<ClientKey> {
        let point = spki.strip_prefix(&P256_SPKI)?;
        if point.len() != 65 || point[0] != 4 {
            return None;
        }
        use aws_lc_rs::agreement::{ParsedPublicKey, UnparsedPublicKey, ECDH_P256};
        ParsedPublicKey::try_from(UnparsedPublicKey::new(&ECDH_P256, point)).ok()?; // on the curve
        Some(ClientKey { spki: spki.to_vec() })
    }
}

impl PublicKeyData for ClientKey {
    fn der_bytes(&self) -> &[u8] {
        &self.spki[P256_SPKI.len()..]
    }
    fn algorithm(&self) -> &'static SignatureAlgorithm {
        &PKCS_ECDSA_P256_SHA256
    }
}

/// A certificate for a client's key, signed by a key that is thrown away: nothing trusts its issuer, it only carries
/// the key. (Signed by the server's key it would chain to the certificate clients pin.)
pub fn client_certificate(key: &ClientKey) -> Result<Vec<u8>, String> {
    let e = |e: rcgen::Error| e.to_string();
    let once = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).map_err(e)?;
    let issuer = rcgen::Issuer::new(params("eryth-pairing")?, once);
    Ok(params("eryth-client")?.signed_by(key, &issuer).map_err(e)?.der().to_vec())
}

/// Accepts a client by its key alone.
#[derive(Debug)]
struct PairedClients {
    allowed: Allowed,
    /// a pairing is pending: a client without a certificate may connect (and only pair)
    pairing: bool,
    provider: Arc<rustls::crypto::CryptoProvider>,
}

impl ClientCertVerifier for PairedClients {
    fn client_auth_mandatory(&self) -> bool {
        !self.pairing
    }
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }
    fn verify_client_cert(
        &self,
        cert: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: UnixTime,
    ) -> Result<ClientCertVerified, Error> {
        match public_key(cert) {
            Some(k) if self.allowed.has(&fingerprint(&k)) => Ok(ClientCertVerified::assertion()),
            // the same answer for an unreadable certificate and an unknown key
            _ => Err(Error::InvalidCertificate(CertificateError::ApplicationVerificationFailure)),
        }
    }
    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Err(Error::General("TLS 1.3 only".into()))
    }
    /// The client holds the private key of the certificate.
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.provider.signature_verification_algorithms)
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ECDSA_NISTP256_SHA256]
    }
}

/// The TLS side of a server: which handshake a new connection gets.
pub struct Tls {
    allowed: Allowed,
    paired: Arc<ServerConfig>,
    pairing: Arc<ServerConfig>,
}

impl Tls {
    pub fn new(id: &Identity, allowed: Allowed) -> Result<Tls, String> {
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let config = |pairing: bool| -> Result<Arc<ServerConfig>, String> {
            let verifier = PairedClients { allowed: allowed.clone(), pairing, provider: provider.clone() };
            let key = PrivatePkcs8KeyDer::from(id.key.secret_pkcs8_der().to_vec());
            let mut c = ServerConfig::builder_with_provider(provider.clone())
                .with_protocol_versions(&[&rustls::version::TLS13])
                .map_err(|e| e.to_string())?
                .with_client_cert_verifier(Arc::new(verifier))
                .with_single_cert(vec![id.cert.clone()], key.into())
                .map_err(|e| format!("identity.pem: {e}"))?;
            // no resumption: a resumed session would not show its certificate again, and outlive a revoke
            c.session_storage = Arc::new(NoServerSessionStorage {});
            c.send_tls13_tickets = 0;
            c.max_early_data_size = 0;
            c.alpn_protocols = vec![b"http/1.1".to_vec()];
            Ok(Arc::new(c))
        };
        Ok(Tls { paired: config(false)?, pairing: config(true)?, allowed })
    }

    pub fn config(&self) -> Arc<ServerConfig> {
        if self.allowed.store.pending().is_some() { self.pairing.clone() } else { self.paired.clone() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    pub const CLIENT: &str = "MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEFQN/wQMsF+pNugTbFfBcBcMHzueoycIUETOWaRvjFJu5tH8gaTkZfGFxOC54rJhF6yrmESL+1NF8WlLynRETeg==";

    #[test]
    fn a_clients_certificate_holds_its_key() {
        let spki = base64::engine::general_purpose::STANDARD.decode(CLIENT).unwrap();
        let cert = client_certificate(&ClientKey::parse(&spki).unwrap()).unwrap();
        assert_eq!(public_key(&CertificateDer::from(cert)).unwrap(), spki);
    }

    #[test]
    fn only_points_on_p256_are_keys() {
        let spki = base64::engine::general_purpose::STANDARD.decode(CLIENT).unwrap();
        let changed = |i: usize, x: u8| {
            let mut k = spki.clone();
            k[i] ^= x;
            k
        };
        for (what, k) in [
            ("off the curve", changed(90, 1)),
            ("another curve", changed(22, 1)),
            ("compressed", changed(26, 6)),
            ("cut short", spki[..90].to_vec()),
            ("too long", [&spki[..], &[0]].concat()),
            ("empty", vec![]),
        ] {
            assert!(ClientKey::parse(&k).is_none(), "{what}");
        }
    }
}
